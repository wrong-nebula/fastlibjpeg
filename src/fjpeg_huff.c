#include "fjpeg_huff_inline.h"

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
            if (vmaxvq_u32(vreinterpretq_u32_u8(eq0)) == 0) {
                dst += 16;
                src += 16;
                vst1q_u8(dst, v1);
                uint8x16_t m = vandq_u8(eq1, vweights);
                uint32_t mask = (uint32_t)vaddv_u8(vget_low_u8(m)) | ((uint32_t)vaddv_u8(vget_high_u8(m)) << 8);
                int k = __builtin_ctz(mask);
                dst[k + 1] = 0x00;
                dst += k + 2;
                src += k + 1;
            } else {
                uint8x16_t m = vandq_u8(eq0, vweights);
                uint32_t mask = (uint32_t)vaddv_u8(vget_low_u8(m)) | ((uint32_t)vaddv_u8(vget_high_u8(m)) << 8);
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
            uint32_t mask = (uint32_t)vaddv_u8(vget_low_u8(m)) | ((uint32_t)vaddv_u8(vget_high_u8(m)) << 8);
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

/* ---------------- Bitwriter lifecycle (Bottom-aligned invariant) ---------------- */

void fjpeg_bw_init(fjpeg_bitwriter_t *bw, uint8_t *raw_buf, size_t raw_cap,
                   uint8_t *out_buf, size_t out_cap, int isa)
{
    bw->bitbuf = 0;
    bw->bits = 0;
    bw->raw_base = raw_buf;
    bw->raw_ptr = raw_buf;
    bw->raw_flush_limit = raw_buf + (raw_cap > 2048 ? raw_cap - 1536 : raw_cap / 2);
    bw->out_ptr = out_buf;
    bw->out_end = out_buf + out_cap;
    bw->overflow = 0;
    bw->isa = isa;
}

void fjpeg_bw_flush_raw(fjpeg_bitwriter_t *bw) {
    size_t len = (size_t)(bw->raw_ptr - bw->raw_base);
    if (len == 0) return;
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
    if (bw->bits >= 8) {
        uint64_t top = bw->bitbuf << (64u - bw->bits);
        uint64_t be = FJPEG_BSWAP64(top);
        memcpy(bw->raw_ptr, &be, 8);
        bw->raw_ptr += (bw->bits >> 3);
        bw->bits &= 7u;
    }
    if (bw->bits > 0) {
        uint32_t pad = 8u - bw->bits;
        uint8_t last_byte = (uint8_t)((bw->bitbuf << pad) | ((1u << pad) - 1u));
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

/* ---------------- External Wrappers (used by scalar fallback) ---------------- */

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
    fjpeg_huff_encode_block_inline(&bw->bitbuf, &bw->bits, &bw->raw_ptr,
                                   zz, nzmask, last_dc, h_dc, h_ac);
}

fjpeg_tok_t *fjpeg_record_block_tokens(
    fjpeg_tok_t *FJPEG_RESTRICT dst,
    const int16_t zz[64],
    uint64_t nzmask,
    int *FJPEG_RESTRICT last_dc,
    int is_chroma,
    uint64_t freq_dc[257],
    uint64_t freq_ac[257])
{
    return fjpeg_record_block_tokens_inline(dst, zz, nzmask, last_dc, is_chroma, freq_dc, freq_ac);
}

/* ---------------- Fast Bottom-Aligned Pass-2 Token Emitter ---------------- */

void fjpeg_huff_emit_tokens(
    fjpeg_bitwriter_t *FJPEG_RESTRICT bw,
    const fjpeg_tok_t *FJPEG_RESTRICT toks,
    size_t n_toks,
    const fjpeg_huff_t *h_dc_y,
    const fjpeg_huff_t *h_ac_y,
    const fjpeg_huff_t *h_dc_c,
    const fjpeg_huff_t *h_ac_c)
{
    FJPEG_ALIGN(64) uint32_t flat[1024];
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
    /* Unroll 4 tokens per outer check (2 flushes of 2 tokens each, bottom-aligned!) */
    while (i + 3 < n_toks) {
        if (FJPEG_UNLIKELY(raw_ptr >= limit)) {
            bw->bitbuf = bitbuf; bw->bits = bits; bw->raw_ptr = raw_ptr;
            fjpeg_bw_flush_raw(bw);
            raw_ptr = bw->raw_ptr;
        }

        uint32_t t0 = toks[i];
        uint32_t t1 = toks[i + 1];
        uint32_t t2 = toks[i + 2];
        uint32_t t3 = toks[i + 3];
        if (FJPEG_UNLIKELY((t0 | t1 | t2 | t3) & FJPEG_TOK_RST_FLAG)) {
            bw->bitbuf = bitbuf; bw->bits = bits; bw->raw_ptr = raw_ptr;
            for (int k = 0; k < 4; k++) {
                uint32_t tk = toks[i++];
                if (tk & FJPEG_TOK_RST_FLAG) {
                    fjpeg_bw_emit_restart(bw, (int)(tk & 7u));
                } else {
                    uint64_t e = flat[((tk >> 4) & 0x300u) | (tk & 0xFFu)];
                    uint32_t hlen = (uint32_t)(e & 31u);
                    uint32_t xlen = (tk >> 8) & 15u;
                    uint64_t comb = ((e >> 5) << xlen) | (tk >> 16);
                    BWB_PUT(bw->bitbuf, bw->bits, comb, hlen + xlen);
                    BWB_FLUSH(bw->bitbuf, bw->bits, bw->raw_ptr);
                }
            }
            bitbuf = bw->bitbuf; bits = bw->bits; raw_ptr = bw->raw_ptr;
            continue;
        }

        /* Pair 0: combine (c0, l0) + (c1, l1) off bitbuf critical path -> ONE shift+OR! */
        uint64_t e0 = flat[((t0 >> 4) & 0x300u) | (t0 & 0xFFu)];
        uint64_t e1 = flat[((t1 >> 4) & 0x300u) | (t1 & 0xFFu)];
        uint32_t hl0 = (uint32_t)(e0 & 31u), xl0 = (t0 >> 8) & 15u;
        uint32_t hl1 = (uint32_t)(e1 & 31u), xl1 = (t1 >> 8) & 15u;
        uint64_t c0 = ((e0 >> 5) << xl0) | (t0 >> 16);
        uint64_t c1 = ((e1 >> 5) << xl1) | (t1 >> 16);
        uint32_t l0 = hl0 + xl0, l1 = hl1 + xl1;
        uint64_t c01 = (c0 << l1) | c1;
        uint32_t l01 = l0 + l1;
        bitbuf = (bitbuf << l01) | c01;
        bits += l01;
        BWB_FLUSH(bitbuf, bits, raw_ptr);

        /* Pair 1: combine (c2, l2) + (c3, l3) off bitbuf critical path -> ONE shift+OR! */
        uint64_t e2 = flat[((t2 >> 4) & 0x300u) | (t2 & 0xFFu)];
        uint64_t e3 = flat[((t3 >> 4) & 0x300u) | (t3 & 0xFFu)];
        uint32_t hl2 = (uint32_t)(e2 & 31u), xl2 = (t2 >> 8) & 15u;
        uint32_t hl3 = (uint32_t)(e3 & 31u), xl3 = (t3 >> 8) & 15u;
        uint64_t c2 = ((e2 >> 5) << xl2) | (t2 >> 16);
        uint64_t c3 = ((e3 >> 5) << xl3) | (t3 >> 16);
        uint32_t l2 = hl2 + xl2, l3 = hl3 + xl3;
        uint64_t c23 = (c2 << l3) | c3;
        uint32_t l23 = l2 + l3;
        bitbuf = (bitbuf << l23) | c23;
        bits += l23;
        BWB_FLUSH(bitbuf, bits, raw_ptr);

        i += 4;
    }

    bw->bitbuf = bitbuf; bw->bits = bits; bw->raw_ptr = raw_ptr;
    while (i < n_toks) {
        if (FJPEG_UNLIKELY(bw->raw_ptr >= bw->raw_flush_limit)) fjpeg_bw_flush_raw(bw);
        uint32_t tk = toks[i++];
        if (tk & FJPEG_TOK_RST_FLAG) {
            fjpeg_bw_emit_restart(bw, (int)(tk & 7u));
        } else {
            uint64_t e = flat[((tk >> 4) & 0x300u) | (tk & 0xFFu)];
            uint32_t hlen = (uint32_t)(e & 31u);
            uint32_t xlen = (tk >> 8) & 15u;
            uint64_t comb = ((e >> 5) << xlen) | (tk >> 16);
            BWB_PUT(bw->bitbuf, bw->bits, comb, hlen + xlen);
            BWB_FLUSH(bw->bitbuf, bw->bits, bw->raw_ptr);
        }
    }
}
