#include "fjpeg_internal.h"
#if defined(__aarch64__) || defined(_M_ARM64)
void fjpeg_encode_scan_neon(fjpeg_scan_state_t *st) {
    /* Placeholder before NEON kernel implementation */
    fjpeg_encode_scan_scalar(st);
}
#endif
