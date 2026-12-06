#include "fjpeg_internal.h"
#if defined(__x86_64__) || defined(_M_X64)
uint8_t *fjpeg_stuff_ff_avx512(uint8_t *FJPEG_RESTRICT dst, const uint8_t *FJPEG_RESTRICT src, size_t len) {
    return fjpeg_stuff_ff_scalar(dst, src, len);
}
void fjpeg_encode_scan_avx512(fjpeg_scan_state_t *st) {
    fjpeg_encode_scan_scalar(st);
}
#endif
