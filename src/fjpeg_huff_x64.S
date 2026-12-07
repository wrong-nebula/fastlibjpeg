/*
 * Hand-tuned x86_64 BMI2 / MOVBE Huffman Batch Encoder (v2) for fjpeg.
 *
 * Key optimizations over compiler-generated C:
 *   1. Zero inner-loop stack spills (bitbuf/bits/raw_ptr/ac_zz/ac_mid/ac_mask/m1/next_exp
 *      all pinned in GPRs; zero memory RMWs in batch loops).
 *   2. Zero-branch 35-instruction 2-symbol AC loop (`.Lac_pair_loop_nozrl`):
 *      - Fast `ac_mask <= 0xFFFF` bypass (1 insn) + 12-insn O(1) `no_zrl64` certificate
 *        proves zero ZRL runs across the entire block before entering the loop -> deletes
 *        the 4-insn ZRL check & branch from EVERY iteration (massive win on Q85/Q95!).
 *      - Pre-loop `bits <= 19` guard proves `bits + l01 <= 19 + 44 = 63 < 64` on EVERY
 *        iteration -> deletes the per-pair overflow check from EVERY iteration!
 *      - Uses BLSR's ZF & CF flags directly for loop exit + even/odd dispatch (zero `test`).
 *      - Schedules `shlx bitbuf, bitbuf, r8` in parallel with `and r8d, 63`.
 *   3. Lazy inter-block EOB flushing (`bits <= 23` block-entry invariant) so 0-AC and
 *      even-AC blocks skip redundant 8-byte stores.
 *   4. Inlined zero-call/ret grayscale batch loop (`fjpeg_huff_batch_gray_bmi2`).
 *
 * System V AMD64 ABI (Linux / BSD / macOS x86_64).
 */
#if defined(__x86_64__) && !defined(_WIN32)

#if defined(__APPLE__)
#define SYM(name) _##name
#define FUNC_TYPE(name)
#define FUNC_SIZE(name)
#define CALL_EXT(name) call _##name
#else
#define SYM(name) name
#define FUNC_TYPE(name) .type name, @function
#define FUNC_SIZE(name) .size name, .-name
#define CALL_EXT(name) call name@PLT
#endif

.intel_syntax noprefix
.text

/* Struct offsets (verified at compile time by _Static_assert in src/fjpeg_huff.c) */
.equ OFF_BW_BITBUF,     0
.equ OFF_BW_BITS,       8
.equ OFF_BW_RAWPTR,    16

.equ OFF_HUFF_EHUFCO,  280
.equ OFF_HUFF_EHUFSI, 1304
.equ OFF_HUFF_EOB,    1560
.equ OFF_HUFF_ZRL,    1564
.equ OFF_HUFF_DCMID,  2624
.equ OFF_HUFF_ACMID,  7744
.equ OFF_ACMID_EOB,  -6184   /* 1560 - 7744 */
.equ OFF_ACMID_ZRL,  -6180   /* 1564 - 7744 */

/* Flush complete bytes from (r12=bitbuf, r13d=bits) -> [r14=raw_ptr],
 * clobbering ONLY r9 and r10. Leaves 0 <= r13d <= 7. */
.macro FLUSH_R9_R10
    mov     r9d, r13d
    neg     r9d
    shlx    r10, r12, r9
    movbe   qword ptr [r14], r10
    mov     r9d, r13d
    shr     r9d, 3
    add     r14, r9
    and     r13d, 7
.endm

/* ============================================================================
 * Internal fast-call single-block encoder: .Lencode_one_block
 *
 * Inputs:
 *   r12  = bitbuf (bottom-aligned, bits <= 23)
 *   r13d = bits   (0..23)
 *   r14  = raw_ptr
 *   rdi  = const int16_t *zz
 *   rbx  = uint64_t nzmask (bit 0 = val_ok certificate, bits 1..63 = AC nz)
 *   ecx  = int32_t last_dc
 *   r10  = const fjpeg_huff_t *h_dc
 *   rsi  = const uint32_t *ac_mid (h_ac->ac_lut + 1024 == h_ac + 7744)
 *
 * Outputs:
 *   r12, r13d, r14 updated (invariant: 0 <= r13d <= 23)
 *   r11d = new_dc (zz[0])
 *
 * Preserves: r12, r13, r14, rsi
 * ============================================================================ */
.p2align 4
.Lencode_one_block:
    /* 1. DC differential encoding (bits <= 23 + 27 = 50 < 64) */
    movsx   r11d, word ptr [rdi]            /* r11d = dc = zz[0] */
    mov     eax, r11d
    sub     eax, ecx                        /* diff = dc - last_dc */
    lea     edx, [rax + 255]
    cmp     edx, 511
    jae     .Ldc_slow

    movsxd  rax, eax
    mov     eax, dword ptr [r10 + OFF_HUFF_DCMID + rax*4]
    shlx    r12, r12, rax
    mov     edx, eax
    and     edx, 63
    shr     eax, 6
    add     r13d, edx
    or      r12, rax

.Lafter_dc:
    /* 2. AC dispatch: single shift yields ac_mask, ZF=(ac_mask==0), CF=val_ok */
    shr     rbx, 1
    jz      .Lzero_ac
    jnc     .Lslow_ac

    add     rdi, 2                          /* ac_zz = zz + 1 */
    xor     r15d, r15d                      /* next_exp = 0 */
    blsr    rbp, rbx                        /* m1 = ac_mask & (ac_mask - 1), ZF=(only 1 AC) */
    jz      .Lsingle_ac

    /* Ensure bits <= 19 ONCE before pair loop -> 19 + 44 = 63 < 64 guarantees zero overflow! */
    cmp     r13d, 19
    ja      .Lflush_pre_loop
.Lpre_zrl_check:
    /* Fast 1-insn bypass: if ac_mask <= 0xFFFF, all indices <= 15 -> zero ZRL possible! */
    cmp     rbx, 65535
    jbe     .Lac_pair_loop_nozrl

    /* O(1) 64-bit ZRL certificate: proves zero >=16-zero gaps across entire block! */
    lea     rax, [rbx + rbx + 1]            /* s = (ac_mask << 1) | 1 */
    lea     rcx, [rax + rax]
    or      rax, rcx                        /* s |= s << 1 */
    mov     rcx, rax
    shl     rcx, 2
    or      rax, rcx                        /* s |= s << 2 */
    mov     rcx, rax
    shl     rcx, 4
    or      rax, rcx                        /* s |= s << 4 */
    mov     rcx, rax
    shl     rcx, 8
    or      rax, rcx                        /* s |= s << 8 */
    lea     rcx, [rax + 1]
    test    rax, rcx
    jnz     .Lac_pair_loop_zrl              /* <1% of blocks actually contain a ZRL run */

    /* ---- Hot Zero-Branch 35-Instruction 2-Symbol AC Loop (no ZRL, no overflow checks!) ---- */
.p2align 4
.Lac_pair_loop_nozrl:
    tzcnt   rax, rbx                        /* i0 */
    tzcnt   rcx, rbp                        /* i1 (parallel with i0!) */
    blsr    rbx, rbp                        /* ac_mask_next = m1 & (m1 - 1) */

    mov     edx, eax
    sub     edx, r15d                       /* r0 = i0 - next_exp */
    lea     r8d, [rcx - 1]
    sub     r8d, eax                        /* r1 = (i1 - 1) - i0 */

    movsx   rax, word ptr [rdi + rax*2]     /* v0 */
    movsx   r10, word ptr [rdi + rcx*2]     /* v1 */
    lea     r15d, [rcx + 1]                 /* next_exp = i1 + 1 */
    shl     rax, 4
    shl     r10, 4
    add     rax, rdx                        /* (v0 << 4) + r0 */
    add     r10, r8                         /* (v1 << 4) + r1 */
    mov     eax, dword ptr [rsi + rax*4]    /* e0 */
    mov     r10d, dword ptr [rsi + r10*4]   /* e1 */

    lea     r8d, [rax + r10]                /* low 6 bits = l0 + l1 (<= 44 < 64) */
    shr     eax, 6                          /* code0 */
    shlx    rax, rax, r10                   /* code0 << (e1 & 63) */
    shr     r10d, 6                         /* code1 */
    or      rax, r10                        /* c01 */

    shlx    r12, r12, r8                    /* bitbuf <<= (r8 & 63) (parallel with and!) */
    and     r8d, 63                         /* l01 */
    or      r12, rax                        /* bitbuf |= c01 */
    add     r13d, r8d                       /* bits += l01 (guaranteed <= 63!) */

    mov     ecx, r13d
    neg     ecx
    shlx    rax, r12, rcx
    movbe   qword ptr [r14], rax
    mov     ecx, r13d
    shr     ecx, 3
    add     r14, rcx
    and     r13d, 7                         /* bits <= 7 */

    blsr    rbp, rbx                        /* ZF=(<2 bits left), CF=(rbx==0)! */
    jnz     .Lac_pair_loop_nozrl
    jc      .Leven_eob                      /* rbx == 0 (even AC count!) */

    /* ---- Odd Tail (no-ZRL proven, bits <= 7 guaranteed!) ---- */
.Lodd_tail_nozrl:
    tzcnt   rax, rbx                        /* i0 (0..62) */
    mov     edx, eax
    sub     edx, r15d                       /* r0 (< 16 guaranteed!) */
    movsx   r9, word ptr [rdi + rax*2]
    shl     r9, 4
    add     r9, rdx
    mov     r9d, dword ptr [rsi + r9*4]     /* e0 */

    xor     ecx, ecx
    cmp     eax, 62
    cmovb   ecx, dword ptr [rsi + OFF_ACMID_EOB]

    lea     r8d, [r9 + rcx]
    shr     r9d, 6
    shlx    r9, r9, rcx
    shr     ecx, 6
    or      r9, rcx

    shlx    r12, r12, r8
    and     r8d, 63
    or      r12, r9
    add     r13d, r8d                       /* bits <= 25 + 38 = 63 */

    FLUSH_R9_R10                            /* bits <= 7 <= 23 */
    ret

.p2align 4
.Leven_eob:
    /* bits <= 7 guaranteed! Append EOB if next_exp < 63 -> bits <= 7 + 16 = 23 (NO FLUSH!) */
    cmp     r15d, 63
    jae     .Leven_done
    mov     eax, dword ptr [rsi + OFF_ACMID_EOB]
    mov     edx, eax
    and     edx, 63
    shlx    r12, r12, rax
    shr     eax, 6
    add     r13d, edx
    or      r12, rax
.Leven_done:
    ret

.p2align 4
.Lzero_ac:
    /* All-zero AC block: lazy flush keeps bits <= 23 */
    cmp     r13d, 47
    jbe     .Lzero_ac_put
    FLUSH_R9_R10
.Lzero_ac_put:
    mov     eax, dword ptr [rsi + OFF_ACMID_EOB]
    mov     edx, eax
    and     edx, 63
    shlx    r12, r12, rax
    shr     eax, 6
    add     r13d, edx
    or      r12, rax
    cmp     r13d, 23
    jbe     .Lzero_ac_ret
    FLUSH_R9_R10
.Lzero_ac_ret:
    ret

.p2align 4
.Lsingle_ac:
    /* Exactly 1 AC symbol right after DC: ensure bits <= 25 (25 + 38 = 63) */
    cmp     r13d, 25
    jbe     .Lodd_tail_zrl_chk
    FLUSH_R9_R10
.Lodd_tail_zrl_chk:
    tzcnt   rax, rbx
    mov     edx, eax
    sub     edx, r15d
    cmp     edx, 16
    jae     .Lodd_zrl
    movsx   r9, word ptr [rdi + rax*2]
    shl     r9, 4
    add     r9, rdx
    mov     r9d, dword ptr [rsi + r9*4]
    xor     ecx, ecx
    cmp     eax, 62
    cmovb   ecx, dword ptr [rsi + OFF_ACMID_EOB]
    lea     r8d, [r9 + rcx]
    shr     r9d, 6
    shlx    r9, r9, rcx
    shr     ecx, 6
    or      r9, rcx
    shlx    r12, r12, r8
    and     r8d, 63
    or      r12, r9
    add     r13d, r8d
    FLUSH_R9_R10
    ret

.p2align 4
.Lflush_pre_loop:
    FLUSH_R9_R10
    jmp     .Lpre_zrl_check

/* ---- Cold Paths (out-of-line so hot no-ZRL loop stays ultra-compact in L1i) ---- */

.p2align 4
.Lac_pair_loop_zrl:
    tzcnt   rax, rbx
    tzcnt   rcx, rbp
    blsr    rbx, rbp
    mov     edx, eax
    sub     edx, r15d
    lea     r8d, [rcx - 1]
    sub     r8d, eax
    mov     r9d, edx
    or      r9d, r8d
    cmp     r9d, 16
    jae     .Lac_pair_zrl_emit

    movsx   rax, word ptr [rdi + rax*2]
    movsx   r10, word ptr [rdi + rcx*2]
    lea     r15d, [rcx + 1]
    shl     rax, 4
    shl     r10, 4
    add     rax, rdx
    add     r10, r8
    mov     eax, dword ptr [rsi + rax*4]
    mov     r10d, dword ptr [rsi + r10*4]

    lea     r8d, [rax + r10]
    shr     eax, 6
    shlx    rax, rax, r10
    shr     r10d, 6
    or      rax, r10

    shlx    r12, r12, r8
    and     r8d, 63
    or      r12, rax
    add     r13d, r8d

    mov     ecx, r13d
    neg     ecx
    shlx    rax, r12, rcx
    movbe   qword ptr [r14], rax
    mov     ecx, r13d
    shr     ecx, 3
    add     r14, rcx
    and     r13d, 7

    blsr    rbp, rbx
    jnz     .Lac_pair_loop_zrl
    jc      .Leven_eob
    jmp     .Lodd_tail_zrl_chk

.Lac_pair_zrl_emit:
    cmp     r13d, 7
    jbe     .Lzrl_r0_chk
    FLUSH_R9_R10
.Lzrl_r0_chk:
    cmp     edx, 16
    jb      .Lzrl_emit_v0
.Lzrl_r0_loop:
    mov     r10d, dword ptr [rsi + OFF_ACMID_ZRL]
    mov     r9d, r10d
    and     r9d, 63
    shlx    r12, r12, r10
    shr     r10d, 6
    or      r12, r10
    add     r13d, r9d
    FLUSH_R9_R10
    sub     edx, 16
    cmp     edx, 16
    jae     .Lzrl_r0_loop
.Lzrl_emit_v0:
    movsx   rax, word ptr [rdi + rax*2]
    shl     rax, 4
    add     rax, rdx
    mov     r10d, dword ptr [rsi + rax*4]
    mov     r9d, r10d
    and     r9d, 63
    shlx    r12, r12, r10
    shr     r10d, 6
    or      r12, r10
    add     r13d, r9d
    FLUSH_R9_R10

    cmp     r8d, 16
    jb      .Lzrl_emit_v1
.Lzrl_r1_loop:
    mov     r10d, dword ptr [rsi + OFF_ACMID_ZRL]
    mov     r9d, r10d
    and     r9d, 63
    shlx    r12, r12, r10
    shr     r10d, 6
    or      r12, r10
    add     r13d, r9d
    FLUSH_R9_R10
    sub     r8d, 16
    cmp     r8d, 16
    jae     .Lzrl_r1_loop
.Lzrl_emit_v1:
    movsx   rax, word ptr [rdi + rcx*2]
    shl     rax, 4
    add     rax, r8
    mov     r10d, dword ptr [rsi + rax*4]
    mov     r9d, r10d
    and     r9d, 63
    shlx    r12, r12, r10
    shr     r10d, 6
    or      r12, r10
    add     r13d, r9d
    FLUSH_R9_R10

    lea     r15d, [rcx + 1]
    blsr    rbp, rbx
    jnz     .Lac_pair_loop_zrl
    jc      .Leven_eob
    jmp     .Lodd_tail_zrl_chk

.Ldc_slow:
    cmp     r13d, 7
    jbe     .Ldc_slow_go
    mov     r9d, r13d
    neg     r9d
    shlx    r8, r12, r9
    movbe   qword ptr [r14], r8
    mov     r9d, r13d
    shr     r9d, 3
    add     r14, r9
    and     r13d, 7
.Ldc_slow_go:
    mov     edx, eax
    sar     edx, 31
    mov     ecx, eax
    xor     ecx, edx
    sub     ecx, edx
    bsr     r9d, ecx
    inc     r9d
    add     eax, edx
    bzhi    eax, eax, r9d
    movzx   ecx, byte ptr [r10 + OFF_HUFF_EHUFSI + r9]
    mov     edx, dword ptr [r10 + OFF_HUFF_EHUFCO + r9*4]
    shlx    rdx, rdx, r9
    or      rdx, rax
    add     ecx, r9d
    shlx    r12, r12, rcx
    or      r12, rdx
    add     r13d, ecx
    jmp     .Lafter_dc

.Lodd_zrl:
    mov     r15d, eax
    cmp     r13d, 7
    jbe     .Lodd_zrl_loop
    FLUSH_R9_R10
.Lodd_zrl_loop:
    mov     r10d, dword ptr [rsi + OFF_ACMID_ZRL]
    mov     r9d, r10d
    and     r9d, 63
    shlx    r12, r12, r10
    shr     r10d, 6
    or      r12, r10
    add     r13d, r9d
    FLUSH_R9_R10
    sub     edx, 16
    cmp     edx, 16
    jae     .Lodd_zrl_loop

    movsx   rax, word ptr [rdi + r15*2]
    shl     rax, 4
    add     rax, rdx
    mov     r10d, dword ptr [rsi + rax*4]
    mov     r9d, r10d
    and     r9d, 63
    shlx    r12, r12, r10
    shr     r10d, 6
    or      r12, r10
    add     r13d, r9d
    FLUSH_R9_R10

    cmp     r15d, 62
    jae     .Lodd_zrl_done
    mov     eax, dword ptr [rsi + OFF_ACMID_EOB]
    mov     edx, eax
    and     edx, 63
    shlx    r12, r12, rax
    shr     eax, 6
    add     r13d, edx
    or      r12, rax
.Lodd_zrl_done:
    ret

.Lslow_ac:
    push    r11
    push    rsi
    sub     rsp, 40
    mov     qword ptr [rsp + 0], r12
    mov     dword ptr [rsp + 8], r13d
    mov     qword ptr [rsp + 16], r14
    lea     r8, [rsi - OFF_HUFF_ACMID]
    lea     rsi, [rdi + 2]
    mov     rdi, rsp
    mov     rdx, rbx
    xor     ecx, ecx
    CALL_EXT(fjpeg_huff_encode_ac_slow_tail)
    mov     r12, qword ptr [rsp + 0]
    mov     r13d, dword ptr [rsp + 8]
    mov     r14, qword ptr [rsp + 16]
    add     rsp, 40
    pop     rsi
    pop     r11
    ret

/* ============================================================================
 * Public: fjpeg_huff_batch_ycc_bmi2
 * ============================================================================ */
.globl SYM(fjpeg_huff_batch_ycc_bmi2)
FUNC_TYPE(fjpeg_huff_batch_ycc_bmi2)
.p2align 4
SYM(fjpeg_huff_batch_ycc_bmi2):
    test    r8d, r8d
    jle     .Lycc_empty

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 120

    mov     qword ptr [rsp +  0], rdi       /* zz_y */
    mov     qword ptr [rsp +  8], rsi       /* nz_y */
    mov     qword ptr [rsp + 16], rdx       /* zz_c */
    mov     qword ptr [rsp + 24], rcx       /* nz_c */
    mov     dword ptr [rsp + 48], r8d       /* count */
    mov     dword ptr [rsp + 52], r9d       /* y_per_mcu */

    mov     rax, qword ptr [rsp + 184]      /* hac_y */
    add     rax, OFF_HUFF_ACMID
    mov     qword ptr [rsp + 32], rax

    mov     rax, qword ptr [rsp + 200]      /* hac_c */
    add     rax, OFF_HUFF_ACMID
    mov     qword ptr [rsp + 40], rax

    mov     rax, qword ptr [rsp + 216]
    mov     eax, dword ptr [rax]
    mov     dword ptr [rsp + 60], eax       /* dc_y */

    mov     rax, qword ptr [rsp + 224]
    mov     eax, dword ptr [rax]
    mov     dword ptr [rsp + 64], eax       /* dc_cb */

    mov     rax, qword ptr [rsp + 232]
    mov     eax, dword ptr [rax]
    mov     dword ptr [rsp + 68], eax       /* dc_cr */

    mov     rax, qword ptr [rsp + 208]      /* bw */
    mov     r12, qword ptr [rax + OFF_BW_BITBUF]
    mov     r13d, dword ptr [rax + OFF_BW_BITS]
    mov     r14, qword ptr [rax + OFF_BW_RAWPTR]

.p2align 4
.Lycc_mcu_loop:
    mov     eax, dword ptr [rsp + 52]
    mov     dword ptr [rsp + 56], eax       /* y_rem */
    mov     ecx, dword ptr [rsp + 60]       /* dc_y */
    mov     rsi, qword ptr [rsp + 32]       /* ac_mid_y */

.p2align 4
.Lycc_y_loop:
    mov     rdi, qword ptr [rsp +  0]
    mov     rax, qword ptr [rsp +  8]
    mov     rbx, qword ptr [rax]
    lea     rdx, [rdi + 128]
    lea     r8,  [rax + 8]
    mov     qword ptr [rsp +  0], rdx
    mov     qword ptr [rsp +  8], r8
    mov     r10, qword ptr [rsp + 176]      /* hdc_y */
    call    .Lencode_one_block
    mov     ecx, r11d
    mov     eax, dword ptr [rsp + 56]
    dec     eax
    mov     dword ptr [rsp + 56], eax
    jnz     .Lycc_y_loop
    mov     dword ptr [rsp + 60], ecx

    /* Cb block */
    mov     rsi, qword ptr [rsp + 40]       /* ac_mid_c */
    mov     rdi, qword ptr [rsp + 16]
    mov     rax, qword ptr [rsp + 24]
    mov     rbx, qword ptr [rax]
    mov     r10, qword ptr [rsp + 192]      /* hdc_c */
    mov     ecx, dword ptr [rsp + 64]
    call    .Lencode_one_block
    mov     dword ptr [rsp + 64], r11d

    /* Cr block */
    mov     rax, qword ptr [rsp + 16]
    lea     rdi, [rax + 128]
    lea     rdx, [rax + 256]
    mov     qword ptr [rsp + 16], rdx
    mov     rax, qword ptr [rsp + 24]
    mov     rbx, qword ptr [rax + 8]
    lea     rdx, [rax + 16]
    mov     qword ptr [rsp + 24], rdx
    mov     r10, qword ptr [rsp + 192]      /* hdc_c */
    mov     ecx, dword ptr [rsp + 68]
    call    .Lencode_one_block
    mov     dword ptr [rsp + 68], r11d

    mov     eax, dword ptr [rsp + 48]
    dec     eax
    mov     dword ptr [rsp + 48], eax
    jnz     .Lycc_mcu_loop

    cmp     r13d, 7
    jbe     .Lycc_store_bw
    FLUSH_R9_R10
.Lycc_store_bw:
    mov     rax, qword ptr [rsp + 208]
    mov     qword ptr [rax + OFF_BW_BITBUF], r12
    mov     dword ptr [rax + OFF_BW_BITS], r13d
    mov     qword ptr [rax + OFF_BW_RAWPTR], r14

    mov     rax, qword ptr [rsp + 216]
    mov     edx, dword ptr [rsp + 60]
    mov     dword ptr [rax], edx
    mov     rax, qword ptr [rsp + 224]
    mov     edx, dword ptr [rsp + 64]
    mov     dword ptr [rax], edx
    mov     rax, qword ptr [rsp + 232]
    mov     edx, dword ptr [rsp + 68]
    mov     dword ptr [rax], edx

    add     rsp, 120
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
.Lycc_empty:
    ret
FUNC_SIZE(fjpeg_huff_batch_ycc_bmi2)

/* ============================================================================
 * Public: fjpeg_huff_batch_gray_bmi2
 * ============================================================================ */
.globl SYM(fjpeg_huff_batch_gray_bmi2)
FUNC_TYPE(fjpeg_huff_batch_gray_bmi2)
.p2align 4
SYM(fjpeg_huff_batch_gray_bmi2):
    test    edx, edx
    jle     .Lgray_empty

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72

    /* Original [rsp + 8] (p_dc_y) is now at [rsp + 128] */
    mov     qword ptr [rsp +  0], rdi       /* zz_y */
    mov     qword ptr [rsp +  8], rsi       /* nz_y */
    mov     dword ptr [rsp + 16], edx       /* count */
    mov     qword ptr [rsp + 24], rcx       /* hdc_y */
    lea     rsi, [r8 + OFF_HUFF_ACMID]      /* ac_mid_y */
    mov     qword ptr [rsp + 32], r9        /* bw */

    mov     r12, qword ptr [r9 + OFF_BW_BITBUF]
    mov     r13d, dword ptr [r9 + OFF_BW_BITS]
    mov     r14, qword ptr [r9 + OFF_BW_RAWPTR]

    mov     rax, qword ptr [rsp + 128]
    mov     ecx, dword ptr [rax]            /* dc_y */

.p2align 4
.Lgray_loop:
    mov     rdi, qword ptr [rsp +  0]
    mov     rax, qword ptr [rsp +  8]
    mov     rbx, qword ptr [rax]
    lea     rdx, [rdi + 128]
    lea     r8,  [rax + 8]
    mov     qword ptr [rsp +  0], rdx
    mov     qword ptr [rsp +  8], r8
    mov     r10, qword ptr [rsp + 24]
    call    .Lencode_one_block
    mov     ecx, r11d
    mov     eax, dword ptr [rsp + 16]
    dec     eax
    mov     dword ptr [rsp + 16], eax
    jnz     .Lgray_loop

    cmp     r13d, 7
    jbe     .Lgray_store_bw
    FLUSH_R9_R10
.Lgray_store_bw:
    mov     rax, qword ptr [rsp + 32]
    mov     qword ptr [rax + OFF_BW_BITBUF], r12
    mov     dword ptr [rax + OFF_BW_BITS], r13d
    mov     qword ptr [rax + OFF_BW_RAWPTR], r14

    mov     rax, qword ptr [rsp + 128]
    mov     dword ptr [rax], ecx

    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
.Lgray_empty:
    ret
FUNC_SIZE(fjpeg_huff_batch_gray_bmi2)

#if !defined(__APPLE__)
.section .note.GNU-stack,"",@progbits
#endif
#endif
