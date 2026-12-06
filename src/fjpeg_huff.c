#include "fjpeg_internal.h"

#include <string.h>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

/* ---------------- 0xFF Byte-Stuffers ---------------- */

uint8_t *fjpeg_stuff_ff_scalar(uint8_t *FJPEG_RESTRICT dst, const uint8_t *FJPEG_RESTRICT src, size_t len) {
    const uint8_t *end = src + len;
    while (src + 8 <= end) {
        uint64_t w;
        memcpy(&w, src, 8);
        uint64_t has_ff = ((w & 0x7F7F7F7F7F7F7F7FULL) + 0x0101010101010101ULL) & w & 0x8080808080808080ULL;
        memcpy(dst, &w, 8);
        if (FJPEG_LIKELY(has_ff == 0)) {
            dst += 8;
            src += 8;
        } else {
            int k = __builtin_ctzll(has_ff) >> 3;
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

#if defined(__aarch64__) || defined(_M_ARM64)
uint8_t *fjpeg_stuff_ff_neon(uint8_t *FJPEG_RESTRICT dst, const uint8_t *FJPEG_RESTRICT src, size_t len) {
    const uint8_t *end = src + len;
    const uint8x16_t vff = vdupq_n_u8(0xFF);
    static const uint8_t bit_weights[16] = {
        1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128
    };
    const uint8x16_t vweights = vld1q_u8(bit_weights);

    /* 32-byte fast path: ~88.2% of 32-byte chunks contain zero 0xFF bytes */
    while (src + 32 <= end) {
        uint8x16_t v0 = vld1q_u8(src);
        uint8x16_t v1 = vld1q_u8(src + 16);
        uint8x16_t eq0 = vceqq_u8(v0, vff);
        uint8x16_t eq1 = vceqq_u8(v1, vff);
        uint8x16_t eq_any = vorrq_u8(eq0, eq1);
        vst1q_u8(dst, v0);
        if (FJPEG_LIKELY(vmaxvq_u32(vreinterpretq_u32_u8(eq_any)) == 0)) {
            vst1q_u8(dst + 16, v1);
            dst += 32;
            src += 32;
        } else {
            /* Check first 16 bytes */
            if (vmaxvq_u32(vreinterpretq_u32_u8(eq0)) == 0) {
                dst += 16;
                src += 16;
                /* Now handle v1 directly */
                vst1q_u8(dst, v1);
                uint8x16_t m = vandq_u8(eq1, vweights);
                uint32_t lo = vaddv_u8(vget_low_u8(m));
                uint32_t hi = vaddv_u8(vget_high_u8(m));
                uint32_t mask = lo | (hi << 8);
                int k = __builtin_ctz(mask);
                dst[k + 1] = 0x00;
                dst += k + 2;
                src += k + 1;
            } else {
                uint8x16_t m = vandq_u8(eq0, vweights);
                uint32_t lo = vaddv_u8(vget_low_u8(m));
                uint32_t hi = vaddv_u8(vget_high_u8(m));
                uint32_t mask = lo | (hi << 8);
                int k = __builtin_ctz(mask);
                dst[k + 1] = 0x00;
                dst += k + 2;
                src += k + 1;
            }
        }
    }
    while (src + 16 <= end) {
        uint8x16_t v0 = vld1q_u8(src);
        uint8x16_t eq0 = vceqq_u8(v0, vff);
        vst1q_u8(dst, v0);
        if (FJPEG_LIKELY(vmaxvq_u32(vreinterpretq_u32_u8(eq0)) == 0)) {
            dst += 16;
            src += 16;
        } else {
            uint8x16_t m = vandq_u8(eq0, vweights);
            uint32_t lo = vaddv_u8(vget_low_u8(m));
            uint32_t hi = vaddv_u8(vget_high_u8(m));
            uint32_t mask = lo | (hi << 8);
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
#endif

/* ---------------- Bitwriter lifecycle ---------------- */

void fjpeg_bw_init(fjpeg_bitwriter_t *bw, uint8_t *raw_buf, size_t raw_cap,
                   uint8_t *out_buf, size_t out_cap, int isa)
{
    bw->bitbuf = 0;
    bw->bits = 0;
    bw->raw_base = raw_buf;
    bw->raw_ptr = raw_buf;
    /* Leave 1536 bytes slack so an entire MCU (up to 6 blocks) never overflows before check */
    bw->raw_flush_limit = raw_buf + (raw_cap > 2048 ? raw_cap - 1536 : raw_cap / 2);
    bw->out_ptr = out_buf;
    bw->out_end = out_buf + out_cap;
    bw->overflow = 0;
    bw->isa = isa;
}

void fjpeg_bw_flush_raw(fjpeg_bitwriter_t *bw) {
    size_t len = (size_t)(bw->raw_ptr - bw->raw_base);
    if (len == 0) return;
    /* Worst case: every byte is 0xFF -> 2*len bytes + 64 bytes SIMD speculative store slack */
    if (FJPEG_UNLIKELY(bw->out_ptr + 2 * len + 64 > bw->out_end)) {
        bw->overflow = 1;
        bw->raw_ptr = bw->raw_base;
        return;
    }
    switch (bw->isa) {
#if defined(__aarch64__) || defined(_M_ARM64)
        case FJPEG_ISA_NEON:
            bw->out_ptr = fjpeg_stuff_ff_neon(bw->out_ptr, bw->raw_base, len);
            break;
#endif
#if defined(__x86_64__) || defined(_M_X64)
        case FJPEG_ISA_AVX512:
            bw->out_ptr = fjpeg_stuff_ff_avx512(bw->out_ptr, bw->raw_base, len);
            break;
        case FJPEG_ISA_AVX2:
            bw->out_ptr = fjpeg_stuff_ff_avx2(bw->out_ptr, bw->raw_base, len);
            break;
#endif
        default:
            bw->out_ptr = fjpeg_stuff_ff_scalar(bw->out_ptr, bw->raw_base, len);
            break;
    }
    bw->raw_ptr = bw->raw_base;
}

void fjpeg_bw_pad_and_flush(fjpeg_bitwriter_t *bw) {
    /* Flush any full bytes remaining in bitbuf */
    if (bw->bits >= 8) {
        uint64_t be = FJPEG_BSWAP64(bw->bitbuf);
        memcpy(bw->raw_ptr, &be, 8);
        uint32_t nb = bw->bits >> 3;
        bw->raw_ptr += nb;
        bw->bitbuf <<= (nb << 3);
        bw->bits &= 7u;
    }
    /* Pad partial byte with 1-bits per JPEG spec */
    if (bw->bits > 0) {
        uint32_t pad = 8u - bw->bits;
        uint64_t ones = ((1ULL << pad) - 1ULL) << (64u - 8u);
        uint8_t last_byte = (uint8_t)((bw->bitbuf | ones) >> 56);
        *bw->raw_ptr++ = last_byte;
        bw->bitbuf = 0;
        bw->bits = 0;
    }
    fjpeg_bw_flush_raw(bw);
}

void fjpeg_bw_emit_restart(fjpeg_bitwriter_t *bw, int rst_num) {
    fjpeg_bw_pad_and_flush(bw);
    if (FJPEG_UNLIKELY(bw->out_ptr + 2 > bw->out_end)) {
        bw->overflow = 1;
        return;
    }
    *bw->out_ptr++ = 0xFF;
    *bw->out_ptr++ = (uint8_t)(0xD0 + (rst_num & 7));
}

/* ---------------- Inline Branchless Bitbuffer Primitives ---------------- */

#define BW_PUT(bitbuf, bits, code, len) do { \
    (bitbuf) |= ((uint64_t)(code)) << (64u - (bits) - (len)); \
    (bits) += (len); \
} while (0)

#define BW_PUT_PACKED(bitbuf, bits, packed) do { \
    uint32_t _p = (packed); \
    uint32_t _l = _p & 31u; \
    (bitbuf) |= ((uint64_t)(_p >> 5)) << (64u - (bits) - _l); \
    (bits) += _l; \
} while (0)

/* Unconditional branchless flush: requires bits < 64. Leaves 0 <= bits <= 7. */
#define BW_FLUSH(bitbuf, bits, raw_ptr) do { \
    uint64_t _be = FJPEG_BSWAP64(bitbuf); \
    memcpy((raw_ptr), &_be, 8); \
    uint32_t _nb = (bits) >> 3; \
    (raw_ptr) += _nb; \
    (bitbuf) <<= (_nb << 3); \
    (bits) &= 7u; \
} while (0)

/* ---------------- Fast Single-Pass Block Huffman Encoder ---------------- */

void fjpeg_huff_encode_block(
    fjpeg_bitwriter_t *FJPEG_RESTRICT bw,
    const int16_t zz[64],
    uint64_t nzmask,
    int *FJPEG_RESTRICT last_dc,
    const fjpeg_huff_t *FJPEG_RESTRICT h_dc,
    const fjpeg_huff_t *FJPEG_RESTRICT h_ac)
{
    if (FJPEG_UNLIKELY(bw->raw_ptr >= bw->raw_flush_limit)) {
        fjpeg_bw_flush_raw(bw);
    }

    uint64_t bitbuf = bw->bitbuf;
    uint32_t bits = bw->bits;
    uint8_t *raw_ptr = bw->raw_ptr;

    /* 1. DC differential encoding */
    int dc = zz[0];
    int diff = dc - *last_dc;
    *last_dc = dc;

    if (FJPEG_LIKELY((uint32_t)(diff + 255) < 511u)) {
        BW_PUT_PACKED(bitbuf, bits, h_dc->dc_lut[diff + 256]);
    } else {
        int32_t mask = diff >> 31;
        uint32_t av = (uint32_t)((diff ^ mask) - mask);
        uint32_t nbits = (uint32_t)(32 - __builtin_clz(av));
        uint32_t extra = (uint32_t)(diff + mask) & ((1u << nbits) - 1u);
        uint32_t hlen = h_dc->ehufsi[nbits];
        uint32_t comb = (h_dc->ehufco[nbits] << nbits) | extra;
        BW_PUT(bitbuf, bits, comb, hlen + nbits);
    }
    /* Now bits <= 7 + 27 = 34. */

    /* 2. AC sparse encoding driven by SIMD-computed 64-bit nzmask! */
    uint64_t ac_mask = nzmask >> 1; /* bits 0..62 correspond to zz[1..63] */
    if (ac_mask == 0) {
        /* All AC coefficients are zero -> emit EOB directly (bits <= 34 + 16 = 50 < 64!) */
        BW_PUT_PACKED(bitbuf, bits, h_ac->eob_packed);
        BW_FLUSH(bitbuf, bits, raw_ptr);
        bw->bitbuf = bitbuf;
        bw->bits = bits;
        bw->raw_ptr = raw_ptr;
        return;
    }

    /* Flush DC first so we enter the 2-per-flush AC loop with bits <= 7! */
    BW_FLUSH(bitbuf, bits, raw_ptr);

    int prev = -1;
    const uint32_t *FJPEG_RESTRICT ac_lut = h_ac->ac_lut;

    /* Unrolled 2x pair loop:
     * At loop entry, bits <= 7.
     * Two AC symbols add at most 26 + 26 = 52 bits -> bits <= 59 < 64!
     * ONE branchless 8-byte flush per 2 non-zero AC coefficients!
     */
    while (ac_mask) {
        /* --- First nonzero AC in pair --- */
        int idx0 = fjpeg_ctz64(ac_mask);
        ac_mask &= ac_mask - 1;
        int run0 = idx0 - prev - 1;
        prev = idx0;
        int v0 = zz[idx0 + 1];

        if (FJPEG_UNLIKELY(run0 >= 16)) {
            uint32_t zrl = h_ac->zrl_packed;
            do {
                BW_PUT_PACKED(bitbuf, bits, zrl);
                BW_FLUSH(bitbuf, bits, raw_ptr);
                run0 -= 16;
            } while (run0 >= 16);
        }

        if (FJPEG_LIKELY((uint32_t)(v0 + 31) < 63u)) {
            BW_PUT_PACKED(bitbuf, bits, ac_lut[(run0 << 6) + v0 + 32]);
        } else {
            int32_t m = v0 >> 31;
            uint32_t av = (uint32_t)((v0 ^ m) - m);
            uint32_t nbits = (uint32_t)(32 - __builtin_clz(av));
            uint32_t extra = (uint32_t)(v0 + m) & ((1u << nbits) - 1u);
            int sym = (run0 << 4) | (int)nbits;
            uint32_t hlen = h_ac->ehufsi[sym];
            uint32_t comb = (h_ac->ehufco[sym] << nbits) | extra;
            BW_PUT(bitbuf, bits, comb, hlen + nbits);
        }

        if (!ac_mask) {
            /* Last AC in block; check EOB right here before single flush! */
            if (prev < 62) {
                BW_PUT_PACKED(bitbuf, bits, h_ac->eob_packed);
            }
            BW_FLUSH(bitbuf, bits, raw_ptr);
            bw->bitbuf = bitbuf;
            bw->bits = bits;
            bw->raw_ptr = raw_ptr;
            return;
        }

        /* --- Second nonzero AC in pair --- */
        int idx1 = fjpeg_ctz64(ac_mask);
        ac_mask &= ac_mask - 1;
        int run1 = idx1 - prev - 1;
        prev = idx1;
        int v1 = zz[idx1 + 1];

        if (FJPEG_UNLIKELY(run1 >= 16)) {
            BW_FLUSH(bitbuf, bits, raw_ptr);
            uint32_t zrl = h_ac->zrl_packed;
            do {
                BW_PUT_PACKED(bitbuf, bits, zrl);
                BW_FLUSH(bitbuf, bits, raw_ptr);
                run1 -= 16;
            } while (run1 >= 16);
        }

        if (FJPEG_LIKELY((uint32_t)(v1 + 31) < 63u)) {
            BW_PUT_PACKED(bitbuf, bits, ac_lut[(run1 << 6) + v1 + 32]);
        } else {
            int32_t m = v1 >> 31;
            uint32_t av = (uint32_t)((v1 ^ m) - m);
            uint32_t nbits = (uint32_t)(32 - __builtin_clz(av));
            uint32_t extra = (uint32_t)(v1 + m) & ((1u << nbits) - 1u);
            int sym = (run1 << 4) | (int)nbits;
            uint32_t hlen = h_ac->ehufsi[sym];
            uint32_t comb = (h_ac->ehufco[sym] << nbits) | extra;
            BW_PUT(bitbuf, bits, comb, hlen + nbits);
        }

        BW_FLUSH(bitbuf, bits, raw_ptr);
    }

    if (prev < 62) {
        BW_PUT_PACKED(bitbuf, bits, h_ac->eob_packed);
        BW_FLUSH(bitbuf, bits, raw_ptr);
    }

    bw->bitbuf = bitbuf;
    bw->bits = bits;
    bw->raw_ptr = raw_ptr;
}

/* ---------------- 2-Pass Optimal Huffman: Compact Token Recorder & Fast Pass-2 ---------------- */

fjpeg_tok_t *fjpeg_record_block_tokens(
    fjpeg_tok_t *FJPEG_RESTRICT dst,
    const int16_t zz[64],
    uint64_t nzmask,
    int *FJPEG_RESTRICT last_dc,
    int is_chroma,
    uint64_t freq_dc[257],
    uint64_t freq_ac[257])
{
    const uint32_t tbl_dc = is_chroma ? 2u : 0u;
    const uint32_t tbl_ac = is_chroma ? 3u : 1u;

    /* DC */
    int dc = zz[0];
    int diff = dc - *last_dc;
    *last_dc = dc;
    if (diff == 0) {
        freq_dc[0]++;
        *dst++ = FJPEG_TOK_MAKE(tbl_dc, 0, 0, 0);
    } else {
        int32_t m = diff >> 31;
        uint32_t av = (uint32_t)((diff ^ m) - m);
        uint32_t nbits = (uint32_t)(32 - __builtin_clz(av));
        uint32_t extra = (uint32_t)(diff + m) & ((1u << nbits) - 1u);
        freq_dc[nbits]++;
        *dst++ = FJPEG_TOK_MAKE(tbl_dc, nbits, nbits, extra);
    }

    /* AC sparse via nzmask */
    uint64_t ac_mask = nzmask >> 1;
    if (ac_mask == 0) {
        freq_ac[0]++;
        *dst++ = FJPEG_TOK_MAKE(tbl_ac, 0, 0, 0);
        return dst;
    }

    int prev = -1;
    while (ac_mask) {
        int idx = fjpeg_ctz64(ac_mask);
        ac_mask &= ac_mask - 1;
        int run = idx - prev - 1;
        prev = idx;
        while (FJPEG_UNLIKELY(run >= 16)) {
            freq_ac[0xF0]++;
            *dst++ = FJPEG_TOK_MAKE(tbl_ac, 0xF0, 0, 0);
            run -= 16;
        }
        int v = zz[idx + 1];
        int32_t m = v >> 31;
        uint32_t av = (uint32_t)((v ^ m) - m);
        uint32_t nbits = (uint32_t)(32 - __builtin_clz(av));
        uint32_t extra = (uint32_t)(v + m) & ((1u << nbits) - 1u);
        uint32_t sym = ((uint32_t)run << 4) | nbits;
        freq_ac[sym]++;
        *dst++ = FJPEG_TOK_MAKE(tbl_ac, sym, nbits, extra);
    }

    if (prev < 62) {
        freq_ac[0]++;
        *dst++ = FJPEG_TOK_MAKE(tbl_ac, 0, 0, 0);
    }
    return dst;
}

void fjpeg_huff_emit_tokens(
    fjpeg_bitwriter_t *FJPEG_RESTRICT bw,
    const fjpeg_tok_t *FJPEG_RESTRICT toks,
    size_t n_toks,
    const fjpeg_huff_t *h_dc_y,
    const fjpeg_huff_t *h_ac_y,
    const fjpeg_huff_t *h_dc_c,
    const fjpeg_huff_t *h_ac_c)
{
    /* Flatten all 4 Huffman tables into a single contiguous 1024-entry L1 LUT!
     * Index = (tbl_id << 8) | sym (0..1023 -> 4 KB total, 100% L1 resident!).
     * Entry = (huff_code << 5) | huff_len.
     */
    uint32_t flat[1024];
    const fjpeg_huff_t *tbls[4] = { h_dc_y, h_ac_y, h_dc_c, h_ac_c };
    for (int t = 0; t < 4; t++) {
        for (int s = 0; s < 256; s++) {
            flat[(t << 8) + s] = (tbls[t]->ehufco[s] << 5) | tbls[t]->ehufsi[s];
        }
    }

    uint64_t bitbuf = bw->bitbuf;
    uint32_t bits = bw->bits;
    uint8_t *raw_ptr = bw->raw_ptr;
    uint8_t *limit = bw->raw_flush_limit;

    size_t i = 0;
    while (i + 1 < n_toks) {
        if (FJPEG_UNLIKELY(raw_ptr >= limit)) {
            bw->bitbuf = bitbuf;
            bw->bits = bits;
            bw->raw_ptr = raw_ptr;
            fjpeg_bw_flush_raw(bw);
            raw_ptr = bw->raw_ptr;
        }

        uint32_t t0 = toks[i];
        uint32_t t1 = toks[i + 1];
        if (FJPEG_UNLIKELY((t0 | t1) & FJPEG_TOK_RST_FLAG)) {
            /* Handle restart marker precisely */
            bw->bitbuf = bitbuf; bw->bits = bits; bw->raw_ptr = raw_ptr;
            for (int k = 0; k < 2; k++) {
                uint32_t tk = toks[i++];
                if (tk & FJPEG_TOK_RST_FLAG) {
                    fjpeg_bw_emit_restart(bw, (int)(tk & 7u));
                } else {
                    uint32_t idx = ((tk >> 4) & 0x300u) | (tk & 0xFFu);
                    uint32_t e = flat[idx];
                    uint32_t hlen = e & 31u;
                    uint32_t xlen = (tk >> 8) & 15u;
                    uint32_t comb = ((e >> 5) << xlen) | (tk >> 16);
                    uint32_t tot = hlen + xlen;
                    BW_PUT(bw->bitbuf, bw->bits, comb, tot);
                    BW_FLUSH(bw->bitbuf, bw->bits, bw->raw_ptr);
                }
            }
            bitbuf = bw->bitbuf; bits = bw->bits; raw_ptr = bw->raw_ptr;
            continue;
        }

        /* Fast branchless 2-token batch -> ONE 8-byte flush! */
        uint32_t idx0 = ((t0 >> 4) & 0x300u) | (t0 & 0xFFu);
        uint32_t e0 = flat[idx0];
        uint32_t hlen0 = e0 & 31u;
        uint32_t xlen0 = (t0 >> 8) & 15u;
        uint32_t comb0 = ((e0 >> 5) << xlen0) | (t0 >> 16);
        BW_PUT(bitbuf, bits, comb0, hlen0 + xlen0);

        uint32_t idx1 = ((t1 >> 4) & 0x300u) | (t1 & 0xFFu);
        uint32_t e1 = flat[idx1];
        uint32_t hlen1 = e1 & 31u;
        uint32_t xlen1 = (t1 >> 8) & 15u;
        uint32_t comb1 = ((e1 >> 5) << xlen1) | (t1 >> 16);
        BW_PUT(bitbuf, bits, comb1, hlen1 + xlen1);

        BW_FLUSH(bitbuf, bits, raw_ptr);
        i += 2;
    }

    if (i < n_toks) {
        uint32_t tk = toks[i];
        bw->bitbuf = bitbuf; bw->bits = bits; bw->raw_ptr = raw_ptr;
        if (tk & FJPEG_TOK_RST_FLAG) {
            fjpeg_bw_emit_restart(bw, (int)(tk & 7u));
        } else {
            uint32_t idx = ((tk >> 4) & 0x300u) | (tk & 0xFFu);
            uint32_t e = flat[idx];
            uint32_t hlen = e & 31u;
            uint32_t xlen = (tk >> 8) & 15u;
            uint32_t comb = ((e >> 5) << xlen) | (tk >> 16);
            BW_PUT(bw->bitbuf, bw->bits, comb, hlen + xlen);
            BW_FLUSH(bw->bitbuf, bw->bits, bw->raw_ptr);
        }
        return;
    }

    bw->bitbuf = bitbuf;
    bw->bits = bits;
    bw->raw_ptr = raw_ptr;
}
