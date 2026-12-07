#ifndef FJPEG_H
#define FJPEG_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    FJPEG_SUBSAMP_420 = 0,
    FJPEG_SUBSAMP_422 = 1,
    FJPEG_SUBSAMP_444 = 2,
    FJPEG_SUBSAMP_GRAY = 3
} fjpeg_subsamp_t;

typedef enum {
    FJPEG_ISA_AUTO = 0,
    FJPEG_ISA_SCALAR = 1,
    FJPEG_ISA_NEON = 2,
    FJPEG_ISA_AVX2 = 3,
    FJPEG_ISA_AVX512 = 4
} fjpeg_isa_t;

typedef struct {
    int quality;            /* 1..100 (default 85) */
    fjpeg_subsamp_t subsamp;/* 420, 422, 444, or GRAY */
    int optimize_coding;    /* 0 = Annex K single-pass, 1 = 2-pass optimal Huffman */
    int restart_in_rows;    /* 0 = none, >0 = DRI every N MCU rows */
    int threads;            /* 1 = single-thread (default), >1 = byte-identical MT (both rst=0 and rst>0, std & opt) */
    fjpeg_isa_t isa;        /* AUTO or explicit backend */
} fjpeg_params_t;

typedef struct fjpeg_ctx fjpeg_ctx_t;

typedef struct {
    double color_ms;
    double dct_quant_ms;
    double huff_ms;
    double stuff_ms;
    double opt_pass2_ms;
    double total_ms;
} fjpeg_profile_t;

/* Initialize default parameters (quality=85, 420, non-opt, no restart, 1 thread, AUTO ISA). */
void fjpeg_default_params(fjpeg_params_t *p);

/* Create/destroy reusable encoder context (holds scratch buffers, zero per-frame malloc). */
fjpeg_ctx_t *fjpeg_ctx_create(void);
void fjpeg_ctx_destroy(fjpeg_ctx_t *ctx);

/* Query runtime-supported best ISA and human-readable name. */
fjpeg_isa_t fjpeg_best_isa(void);
int fjpeg_isa_supported(fjpeg_isa_t isa);
const char *fjpeg_isa_name(fjpeg_isa_t isa);

/* Upper bound on output JPEG size for pre-allocation. */
size_t fjpeg_max_output_size(int width, int height, fjpeg_subsamp_t subsamp);

/*
 * Encode RGB24 (or 8-bit grayscale when params->subsamp == FJPEG_SUBSAMP_GRAY)
 * into caller-provided `out_buf` of capacity `out_cap`.
 * `stride` is row stride in bytes (if 0, defaults to width*3 for RGB or width for GRAY).
 * On success returns 0 and sets `*out_size` to exact JPEG byte length.
 * On error returns negative error code.
 */
int fjpeg_encode(
    fjpeg_ctx_t *ctx,
    const uint8_t *src,
    int width,
    int height,
    int stride,
    const fjpeg_params_t *params,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_size);

/* Retrieve last encode phase timings (populated if compiled with -DFJPEG_ENABLE_PROFILE). */
void fjpeg_get_last_profile(const fjpeg_ctx_t *ctx, fjpeg_profile_t *prof);

#ifdef __cplusplus
}
#endif

#endif /* FJPEG_H */
