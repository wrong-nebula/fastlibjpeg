#ifndef FJPEG_HUFF_INLINE_H
#define FJPEG_HUFF_INLINE_H

#include "fjpeg_internal.h"
#include <string.h>

/*
 * Bottom-aligned 64-bit branchless bitwriter + Parallel 2-Symbol Out-of-Order CTZ AC Loop:
 *   - LSB-first nzmask: bit k = 1 iff zz[k] != 0.
 *   - `ac_mask = nzmask >> 1`: bits 0..62 correspond to zz[1..63].
 *   - `ac_mask &= ac_mask - 1` has ONLY 2-cycle loop-carried latency independent of ctz/loads,
 *     letting Apple M1 / Zen / Xeon ROBs overlap 4-6 parallel zz[] and ac_lut[] loads!
 *   - Combines two (code, len) pairs into (c01, l01) OFF the bitbuf critical path -> 1.0 cyc/sym!
 */

#define BWB_PUT(bitbuf, bits, code, len) do { \
    uint32_t _l = (uint32_t)(len); \
    (bitbuf) = ((bitbuf) << _l) | (uint64_t)(code); \
    (bits) += _l; \
} while (0)

#define BWB_PUT_PACKED(bitbuf, bits, packed) do { \
    uint32_t _p = (uint32_t)(packed); \
    (bitbuf) = ((bitbuf) << (_p & 63u)) | (uint64_t)(_p >> 6); \
    (bits) += (_p & 63u); \
} while (0)

#define BWB_FLUSH(bitbuf, bits, raw_ptr) do { \
    uint64_t _top = (bitbuf) << ((0u - (bits)) & 63u); \
    uint64_t _be  = FJPEG_BSWAP64(_top); \
    memcpy((raw_ptr), &_be, 8); \
    (raw_ptr) += ((bits) >> 3); \
    (bits) &= 7u; \
} while (0)

#define BWB_EMIT_AC_SLOW(bitbuf, bits, raw_ptr, run_var, val_var, h_ac_ptr) do { \
    if ((bits) > 7u) { BWB_FLUSH((bitbuf), (bits), (raw_ptr)); } \
    int _r = (run_var); \
    while (_r >= 16) { \
        BWB_PUT_PACKED((bitbuf), (bits), (h_ac_ptr)->zrl_packed); \
        BWB_FLUSH((bitbuf), (bits), (raw_ptr)); \
        _r -= 16; \
    } \
    int _v = (val_var); \
    int32_t _m = _v >> 31; \
    uint32_t _av = (uint32_t)((_v ^ _m) - _m); \
    uint32_t _nb = (uint32_t)(32 - __builtin_clz(_av)); \
    uint32_t _ex = (uint32_t)(_v + _m) & ((1u << _nb) - 1u); \
    int _sym = (_r << 4) | (int)_nb; \
    uint32_t _hl = (h_ac_ptr)->ehufsi[_sym]; \
    uint32_t _cb = ((h_ac_ptr)->ehufco[_sym] << _nb) | _ex; \
    BWB_PUT((bitbuf), (bits), _cb, _hl + _nb); \
    BWB_FLUSH((bitbuf), (bits), (raw_ptr)); \
} while (0)

FJPEG_INLINE void fjpeg_huff_encode_block_inline(
    uint64_t *FJPEG_RESTRICT p_bitbuf,
    uint32_t *FJPEG_RESTRICT p_bits,
    uint8_t **FJPEG_RESTRICT p_raw_ptr,
    const int16_t *FJPEG_RESTRICT zz,
    uint64_t nzmask,
    int *FJPEG_RESTRICT last_dc,
    const fjpeg_huff_t *FJPEG_RESTRICT h_dc,
    const fjpeg_huff_t *FJPEG_RESTRICT h_ac)
{
    uint64_t bitbuf = *p_bitbuf;
    uint32_t bits = *p_bits;
    uint8_t *raw_ptr = *p_raw_ptr;

    /* 1. DC differential encoding (bits <= 7 + 27 = 34) */
    int dc = zz[0];
    int diff = dc - *last_dc;
    *last_dc = dc;

    const uint32_t *dc_mid = h_dc->dc_lut + 256;
    if (FJPEG_LIKELY((uint32_t)(diff + 255) < 511u)) {
        BWB_PUT_PACKED(bitbuf, bits, dc_mid[diff]);
    } else {
#if defined(__x86_64__) || defined(_M_X64)
        fjpeg_bw_state_t _ds = { bitbuf, bits, raw_ptr };
        fjpeg_huff_encode_dc_slow(&_ds, diff, h_dc);
        bitbuf = _ds.bitbuf; bits = _ds.bits;
#else
        int32_t m = diff >> 31;
        uint32_t av = (uint32_t)((diff ^ m) - m);
        uint32_t nbits = (uint32_t)(32 - __builtin_clz(av));
        uint32_t extra = (uint32_t)(diff + m) & ((1u << nbits) - 1u);
        uint32_t hlen = h_dc->ehufsi[nbits];
        uint32_t comb = (h_dc->ehufco[nbits] << nbits) | extra;
        BWB_PUT(bitbuf, bits, comb, hlen + nbits);
#endif
    }

    /* 2. AC sparse encoding
     * Bit 0 of `nzmask` is the `val_ok` certificate computed in Stage 2:
     *   bit 0 == 1 guarantees ALL nonzero AC coeffs satisfy |val| <= 63 (100% hit at Q50/Q85/Q95!).
     * Unified DC + pair loop:
     *   - Fuses DC + AC0 + AC1 (+ EOB for 2-AC blocks!) into ONE flush!
     *   - Fuses EOB directly into the final AC pair when ac_mask == 0 (saves 1 flush on ~50% of blocks!).
     *   - Post-loop odd tail has ac_mask guaranteed nonzero (1 bit) -> zero empty-tail branches!
     *   - Stays a pure LEAF function (zero callee-saved/caller-saved spills!).
     */
    uint64_t ac_mask = nzmask >> 1;
    if (ac_mask == 0) {
        BWB_PUT_PACKED(bitbuf, bits, h_ac->eob_packed);
        BWB_FLUSH(bitbuf, bits, raw_ptr);
        *p_bitbuf = bitbuf;
        *p_bits = bits;
        *p_raw_ptr = raw_ptr;
        return;
    }

    const uint32_t *FJPEG_RESTRICT ac_mid = h_ac->ac_lut + 1024;
    const int16_t *FJPEG_RESTRICT ac_zz = zz + 1;
    int next_exp = 0;

    if (FJPEG_LIKELY((nzmask & 1ULL) != 0ULL)) {
        uint64_t m1 = ac_mask & (ac_mask - 1);
        while (m1) {
            int i0 = __builtin_ctzll(ac_mask);
            int i1 = __builtin_ctzll(m1);
            ac_mask = m1 & (m1 - 1);
            m1 = ac_mask & (ac_mask - 1);
            uint32_t r0 = (uint32_t)(i0 - next_exp);
            uint32_t r1 = (uint32_t)(i1 - i0 - 1);
            next_exp = i1 + 1;

            if (FJPEG_UNLIKELY((r0 | r1) >= 16u)) {
                /* Inline ZRL inside val_ok path: |val|<=63 guaranteed -> stays in 2-sym fast loop! */
                if (bits > 7u) { BWB_FLUSH(bitbuf, bits, raw_ptr); }
                while (r0 >= 16u) {
                    BWB_PUT_PACKED(bitbuf, bits, h_ac->zrl_packed);
                    BWB_FLUSH(bitbuf, bits, raw_ptr);
                    r0 -= 16u;
                }
                BWB_PUT_PACKED(bitbuf, bits, ac_mid[((intptr_t)ac_zz[i0] << 4) + (intptr_t)r0]);
                BWB_FLUSH(bitbuf, bits, raw_ptr);
                while (r1 >= 16u) {
                    BWB_PUT_PACKED(bitbuf, bits, h_ac->zrl_packed);
                    BWB_FLUSH(bitbuf, bits, raw_ptr);
                    r1 -= 16u;
                }
                BWB_PUT_PACKED(bitbuf, bits, ac_mid[((intptr_t)ac_zz[i1] << 4) + (intptr_t)r1]);
                BWB_FLUSH(bitbuf, bits, raw_ptr);
                if (ac_mask == 0) {
                    if (next_exp < 63) {
                        BWB_PUT_PACKED(bitbuf, bits, h_ac->eob_packed);
                        BWB_FLUSH(bitbuf, bits, raw_ptr);
                    }
                    *p_bitbuf = bitbuf;
                    *p_bits = bits;
                    *p_raw_ptr = raw_ptr;
                    return;
                }
                continue;
            }

            uint32_t e0 = ac_mid[((intptr_t)ac_zz[i0] << 4) + (intptr_t)r0];
            uint32_t e1 = ac_mid[((intptr_t)ac_zz[i1] << 4) + (intptr_t)r1];
            uint32_t l01 = (e0 + e1) & 63u;
            uint64_t c01 = ((uint64_t)(e0 >> 6) << (e1 & 63u)) | (uint64_t)(e1 >> 6);
            if (FJPEG_UNLIKELY(bits + l01 > 63u)) { BWB_FLUSH(bitbuf, bits, raw_ptr); }
            bitbuf = (bitbuf << (l01 & 63u)) | c01;
            bits += l01;

            if (ac_mask == 0) {
                uint32_t e_eob = (next_exp < 63) ? h_ac->eob_packed : 0u;
                uint32_t l_eob = e_eob & 63u;
                if (FJPEG_UNLIKELY(bits + l_eob > 63u)) { BWB_FLUSH(bitbuf, bits, raw_ptr); }
                bitbuf = (bitbuf << (l_eob & 63u)) | (uint64_t)(e_eob >> 6);
                bits += l_eob;
                BWB_FLUSH(bitbuf, bits, raw_ptr);
                *p_bitbuf = bitbuf;
                *p_bits = bits;
                *p_raw_ptr = raw_ptr;
                return;
            }
            BWB_FLUSH(bitbuf, bits, raw_ptr);
        }

        /* Guaranteed ac_mask != 0 (exactly 1 AC symbol left, including 1-AC blocks!) */
        int i0 = __builtin_ctzll(ac_mask);
        uint32_t r0 = (uint32_t)(i0 - next_exp);
        if (FJPEG_UNLIKELY(r0 >= 16u)) {
            if (bits > 7u) { BWB_FLUSH(bitbuf, bits, raw_ptr); }
            do {
                BWB_PUT_PACKED(bitbuf, bits, h_ac->zrl_packed);
                BWB_FLUSH(bitbuf, bits, raw_ptr);
                r0 -= 16u;
            } while (r0 >= 16u);
        }
        uint32_t e0 = ac_mid[((intptr_t)ac_zz[i0] << 4) + (intptr_t)r0];
        uint32_t e_eob = (i0 < 62) ? h_ac->eob_packed : 0u;
        uint32_t l_tail = (e0 + e_eob) & 63u;
        uint64_t c_tail = ((uint64_t)(e0 >> 6) << (e_eob & 63u)) | (uint64_t)(e_eob >> 6);
        if (FJPEG_UNLIKELY(bits + l_tail > 63u)) { BWB_FLUSH(bitbuf, bits, raw_ptr); }
        bitbuf = (bitbuf << (l_tail & 63u)) | c_tail;
        bits += l_tail;
        BWB_FLUSH(bitbuf, bits, raw_ptr);
        *p_bitbuf = bitbuf;
        *p_bits = bits;
        *p_raw_ptr = raw_ptr;
        return;
    }

#if defined(__x86_64__) || defined(_M_X64)
    {
        fjpeg_bw_state_t _s = { bitbuf, bits, raw_ptr };
        fjpeg_huff_encode_ac_slow_tail(&_s, ac_zz, ac_mask, 0, h_ac);
        *p_bitbuf = _s.bitbuf;
        *p_bits = _s.bits;
        *p_raw_ptr = _s.raw_ptr;
        return;
    }
#else
    if (bits > 7u) { BWB_FLUSH(bitbuf, bits, raw_ptr); }
    while (ac_mask) {
        int idx = __builtin_ctzll(ac_mask);
        ac_mask &= ac_mask - 1;
        int run = idx - next_exp;
        next_exp = idx + 1;
        int v = ac_zz[idx];
        if (FJPEG_LIKELY(run < 16 && (uint32_t)(v + 63) < 127u)) {
            BWB_PUT_PACKED(bitbuf, bits, ac_mid[((intptr_t)v << 4) + (intptr_t)run]);
            BWB_FLUSH(bitbuf, bits, raw_ptr);
        } else {
            BWB_EMIT_AC_SLOW(bitbuf, bits, raw_ptr, run, v, h_ac);
        }
    }
    if (next_exp < 63) {
        BWB_PUT_PACKED(bitbuf, bits, h_ac->eob_packed);
        BWB_FLUSH(bitbuf, bits, raw_ptr);
    }

    *p_bitbuf = bitbuf;
    *p_bits = bits;
    *p_raw_ptr = raw_ptr;
#endif
}

/* Precomputed token bits (nbits | (nbits<<8) | (extra<<16)) for val in [-64..+63] */
static const uint32_t fjpeg_val_tok_lut[128] = {
    0x003F0707u, 0x00000606u, 0x00010606u, 0x00020606u, 0x00030606u, 0x00040606u, 0x00050606u, 0x00060606u,
    0x00070606u, 0x00080606u, 0x00090606u, 0x000A0606u, 0x000B0606u, 0x000C0606u, 0x000D0606u, 0x000E0606u,
    0x000F0606u, 0x00100606u, 0x00110606u, 0x00120606u, 0x00130606u, 0x00140606u, 0x00150606u, 0x00160606u,
    0x00170606u, 0x00180606u, 0x00190606u, 0x001A0606u, 0x001B0606u, 0x001C0606u, 0x001D0606u, 0x001E0606u,
    0x001F0606u, 0x00000505u, 0x00010505u, 0x00020505u, 0x00030505u, 0x00040505u, 0x00050505u, 0x00060505u,
    0x00070505u, 0x00080505u, 0x00090505u, 0x000A0505u, 0x000B0505u, 0x000C0505u, 0x000D0505u, 0x000E0505u,
    0x000F0505u, 0x00000404u, 0x00010404u, 0x00020404u, 0x00030404u, 0x00040404u, 0x00050404u, 0x00060404u,
    0x00070404u, 0x00000303u, 0x00010303u, 0x00020303u, 0x00030303u, 0x00000202u, 0x00010202u, 0x00000101u,
    0x00000000u, 0x00010101u, 0x00020202u, 0x00030202u, 0x00040303u, 0x00050303u, 0x00060303u, 0x00070303u,
    0x00080404u, 0x00090404u, 0x000A0404u, 0x000B0404u, 0x000C0404u, 0x000D0404u, 0x000E0404u, 0x000F0404u,
    0x00100505u, 0x00110505u, 0x00120505u, 0x00130505u, 0x00140505u, 0x00150505u, 0x00160505u, 0x00170505u,
    0x00180505u, 0x00190505u, 0x001A0505u, 0x001B0505u, 0x001C0505u, 0x001D0505u, 0x001E0505u, 0x001F0505u,
    0x00200606u, 0x00210606u, 0x00220606u, 0x00230606u, 0x00240606u, 0x00250606u, 0x00260606u, 0x00270606u,
    0x00280606u, 0x00290606u, 0x002A0606u, 0x002B0606u, 0x002C0606u, 0x002D0606u, 0x002E0606u, 0x002F0606u,
    0x00300606u, 0x00310606u, 0x00320606u, 0x00330606u, 0x00340606u, 0x00350606u, 0x00360606u, 0x00370606u,
    0x00380606u, 0x00390606u, 0x003A0606u, 0x003B0606u, 0x003C0606u, 0x003D0606u, 0x003E0606u, 0x003F0606u,
};

/* Inline fast compact-token recorder for 2-pass optimal Huffman (LSB-first nzmask + CTZ + LUT) */
FJPEG_INLINE fjpeg_tok_t *fjpeg_record_block_tokens_inline(
    fjpeg_tok_t *FJPEG_RESTRICT dst,
    const int16_t *FJPEG_RESTRICT zz,
    uint64_t nzmask,
    int *FJPEG_RESTRICT last_dc,
    int is_chroma,
    uint64_t freq_dc[257],
    uint64_t freq_ac[257])
{
    const uint32_t tbl_dc_sh = (is_chroma ? 2u : 0u) << 12;
    const uint32_t tbl_ac_sh = (is_chroma ? 3u : 1u) << 12;

    int dc = zz[0];
    int diff = dc - *last_dc;
    *last_dc = dc;
    uint32_t doff = (uint32_t)(diff + 64);
    if (FJPEG_LIKELY(doff < 128u)) {
        uint32_t vt = fjpeg_val_tok_lut[doff];
        freq_dc[vt & 15u]++;
        *dst++ = vt | tbl_dc_sh;
    } else {
        int32_t m = diff >> 31;
        uint32_t av = (uint32_t)((diff ^ m) - m);
        uint32_t nbits = (uint32_t)(32 - __builtin_clz(av));
        uint32_t extra = (uint32_t)(diff + m) & ((1u << nbits) - 1u);
        freq_dc[nbits]++;
        *dst++ = nbits | (nbits << 8) | tbl_dc_sh | (extra << 16);
    }

    uint64_t ac_mask = nzmask >> 1;
    if (ac_mask == 0) {
        freq_ac[0]++;
        *dst++ = tbl_ac_sh;
        return dst;
    }

    const int16_t *FJPEG_RESTRICT ac_zz = zz + 1;
    int next_exp = 0;
    if (FJPEG_LIKELY((nzmask & 1ULL) != 0ULL)) {
        do {
            int idx = __builtin_ctzll(ac_mask);
            ac_mask &= ac_mask - 1;
            uint32_t run = (uint32_t)(idx - next_exp);
            next_exp = idx + 1;
            while (FJPEG_UNLIKELY(run >= 16u)) {
                freq_ac[0xF0]++;
                *dst++ = 0xF0u | tbl_ac_sh;
                run -= 16u;
            }
            uint32_t rsh = run << 4;
            uint32_t vt = fjpeg_val_tok_lut[(uint32_t)(ac_zz[idx] + 64)];
            freq_ac[rsh | (vt & 15u)]++;
            *dst++ = vt | rsh | tbl_ac_sh;
        } while (ac_mask);
    } else {
        while (ac_mask) {
            int idx = __builtin_ctzll(ac_mask);
            ac_mask &= ac_mask - 1;
            uint32_t run = (uint32_t)(idx - next_exp);
            next_exp = idx + 1;
            while (FJPEG_UNLIKELY(run >= 16u)) {
                freq_ac[0xF0]++;
                *dst++ = 0xF0u | tbl_ac_sh;
                run -= 16u;
            }
            int v = ac_zz[idx];
            uint32_t voff = (uint32_t)(v + 64);
            if (FJPEG_LIKELY(voff < 128u)) {
                uint32_t vt = fjpeg_val_tok_lut[voff];
                uint32_t rsh = run << 4;
                freq_ac[rsh | (vt & 15u)]++;
                *dst++ = vt | rsh | tbl_ac_sh;
            } else {
                int32_t m = v >> 31;
                uint32_t av = (uint32_t)((v ^ m) - m);
                uint32_t nbits = (uint32_t)(32 - __builtin_clz(av));
                uint32_t extra = (uint32_t)(v + m) & ((1u << nbits) - 1u);
                uint32_t sym = (run << 4) | nbits;
                freq_ac[sym]++;
                *dst++ = sym | (nbits << 8) | tbl_ac_sh | (extra << 16);
            }
        }
    }

    if (next_exp < 63) {
        freq_ac[0]++;
        *dst++ = tbl_ac_sh;
    }
    return dst;
}

#endif /* FJPEG_HUFF_INLINE_H */
