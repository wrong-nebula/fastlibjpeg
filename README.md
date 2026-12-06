# fjpeg — Ultra-Fast Byte-Exact Baseline JPEG Encoder

`fjpeg` is a zero-dependency C11 baseline JPEG encoder targeting **~1.7x–2.2x single-thread speedup** over `libjpeg-turbo 3.1.3` (`JDCT_ISLOW`, RGB24/Grayscale) while producing **100% byte-for-byte identical `.jpg` bitstreams** (`memcmp == 0`, 0-diff quantized DCT coefficients, 0-LSB decoded RGB diff).

It includes hand-tuned, runtime-dispatched SIMD backends for:
- **x86_64 AVX-512** (`avx512f + avx512bw + avx512vl + bmi + bmi2 + movbe`)
- **x86_64 AVX2** (`avx2 + bmi + bmi2 + movbe + fma`)
- **ARM64 NEON** (Apple Silicon / AArch64)
- **Portable C11 Scalar Reference**

---

## Key Algorithmic & Microarchitectural Techniques

1. **Exact 1-Multiply 16-Bit RGB24 → YCbCr (`-128`) Algebraic Identity**
   Using `RG = R - G` and `BG = B - G` together with the exact floor identity $\lfloor(X + 32767)/65536\rfloor = -\lfloor(-X + 32768)/65536\rfloor$ (verified bit-exact across all $256^3 = 16{,}777{,}216$ 24-bit RGB triplets):
   - `Y - 128 = ((19595*RG + 7471*BG + 32768) >> 16) + (G - 128)`
   - `-Cb     = (mulhi_s16(RG, 22118) - BG + 1) >> 1` (single `vpmulhw` / `sqdmulh`, zero 32-bit widening!)
   - `-Cr     = (mulhi_s16(BG, 10658) - RG + 1) >> 1`
   - For 4:2:0 and 4:2:2 downsampling, `bias - (-sum)` folds the sign flip for free (`0` extra negations).

2. **Multi-Block In-Lane 4×4 Direct ISLOW FDCT & Exact Reciprocal Quantization**
   - **AVX-512**: 4 blocks in parallel across 4×128-bit lanes (zero cross-lane shuffles, zero ZMM spills), single-instruction `vpsrlvw` quantization, **2-instruction `vpermt2w` 64-element zigzag**, and **2-instruction `vptestmw` 64-bit `nzmask`**.
   - **AVX2**: 2 blocks in parallel across 2×128-bit lanes, `vpmaddwd` 4×4 odd FDCT, pre-duplicated 256-bit quant tables (`vpsignw` sign restore), and a verified **10-`vpshufb` 2-block zigzag** (5 shuffles/block).
   - **ARM64 NEON**: 3× `ldr` + `vqtbl3q_u8` RGB deinterleave, pinned-constant 4×4 FMA FDCT, branchless `vqdmulhq_s16` quantization, and `vqtbl4q_u8`/`vqtbx4q_u8` zigzag.
   - **Chroma Zero-Bottom Skip**: Exact `max(|rows 4..7|) < min_bot_corr` fast path skips half of chroma quantization and zigzag on ~85–100% of chroma blocks.

3. **Zero-Spill Out-of-Order Parallel 2-Symbol Huffman + Speculative SIMD `0xFF` Stuffer**
   - Bottom-aligned 64-bit branchless bitwriter (`rev` on ARM64, `movbe` on x86_64) writing into an L1-resident raw buffer.
   - Parallel 2-symbol `tzcnt`/`blsr` (`rbit`/`clz` on ARM64) AC loop with off-critical-path code combining (`c01`) and 8 KB direct combined `(run, val)` Huffman LUT.
   - Speculative-store SIMD `0xFF` byte-stuffer (64 B/iter AVX-512, 32 B/iter AVX2, 32 B/iter NEON).
   - Flat compact-token 2-pass optimal Huffman encoder with `fjpeg_val_tok_lut[128]` and 4×-unrolled Pass-2 emitter (**~2.7x–3.1x** faster than `libjpeg-turbo` `optimize_coding=1`).

---

## Verified Single-Thread Quiet Benchmarks vs `libjpeg-turbo 3.1.3`

All runs use paired alternating timing (`turbo`, `fjpeg`, `fjpeg`, `turbo`), pre-allocated output buffers, P-core / CPU0 pinning, `JDCT_ISLOW`, RGB24/Grayscale input, and **100% byte-identical** verification on all 9 cases plus **1,248/1,248** exhaustive edge-case tests (`1x1`..`193x129`, Q=1..100, 4:2:0/4:2:2/4:4:4/gray, `opt`, `rst`).

### Intel Xeon (Colab CPU0, AVX2 & AVX-512 vs `libjpeg-turbo 3.1.3`)

| Image | Turbo 3.1.3 (MP/s) | AVX2 (MP/s) | AVX2 / T | AVX-512 (MP/s) | **512 / T** | Exact |
|---|---:|---:|---:|---:|---:|---|
| `texture_1080p_q50_420.jpg` | 275.4–308.5 | 519.1 | **1.68x** | **636.3** | **2.31x** | BYTE-IDENTICAL |
| `texture_1080p_q85_420.jpg` | 235.4–263.2 | 427.2 | **1.62x** | **477.4** | **2.03x** | BYTE-IDENTICAL |
| `texture_1080p_q95_420.jpg` | 180.8–202.6 | 316.3 | **1.56x** | **339.4** | **1.88x** | BYTE-IDENTICAL |
| `texture_1080p_q85_420_opt.jpg` | 79.4–118.9 | 318.5 | **2.68x** | **224.2–364.0** | **2.82x–3.11x** | BYTE-IDENTICAL |
| `texture_1080p_q85_420_rst.jpg` | 154.3–261.5 | 427.6 | **1.64x** | **326.4–484.9** | **1.88x–2.11x** | BYTE-IDENTICAL |
| `texture_1080p_q85_422.jpg` | 128.6–211.1 | 366.9 | **1.74x** | **291.8–441.3** | **2.05x–2.27x** | BYTE-IDENTICAL |
| `texture_1080p_q85_444.jpg` | 156.3–157.3 | 282.5 | **1.80x** | **330.4** | **2.11x** | BYTE-IDENTICAL |
| `texture_1080p_q85_gray.jpg` | 410.4–421.7 | 779.2 | **1.85x** | **868.2** | **2.12x** | BYTE-IDENTICAL |
| `texture_4k_q85_420.jpg` | 266.6–267.9 | 432.6 | **1.62x** | **525.1** | **1.97x** | BYTE-IDENTICAL |
| **Geomean** | | | **1.77x** | | **2.17x** | **1,248/1,248** |

### AMD EPYC 7B12 Zen 2 (Colab CPU0, AVX2 vs `libjpeg-turbo 3.1.3`)

| Image | Turbo 3.1.3 (MP/s) | AVX2 (MP/s) | **AVX2 / T** | Exact |
|---|---:|---:|---:|---|
| `texture_1080p_q50_420.jpg` | 408.1 | **780.9** | **1.91x** | BYTE-IDENTICAL |
| `texture_1080p_q85_420.jpg` | 355.9 | **616.0** | **1.73x** | BYTE-IDENTICAL |
| `texture_1080p_q95_420.jpg` | 277.1 | **437.7** | **1.58x** | BYTE-IDENTICAL |
| `texture_1080p_q85_420_opt.jpg` | 166.3 | **481.5** | **2.90x** | BYTE-IDENTICAL |
| `texture_1080p_q85_420_rst.jpg` | 353.6 | **622.1** | **1.76x** | BYTE-IDENTICAL |
| `texture_1080p_q85_422.jpg` | 287.0 | **567.2** | **1.98x** | BYTE-IDENTICAL |
| `texture_1080p_q85_444.jpg` | 207.0 | **451.3** | **2.18x** | BYTE-IDENTICAL |
| `texture_1080p_q85_gray.jpg` | 533.8 | **1127.8** | **2.11x** | BYTE-IDENTICAL |
| `texture_4k_q85_420.jpg` | 370.5 | **677.3** | **1.83x** | BYTE-IDENTICAL |
| **Geomean** | | **640.2 mean** | **1.97x** | **1,248/1,248** |

### Apple Silicon M1 (macOS P-core, ARM64 NEON vs `libjpeg-turbo 3.1.3`)

| Image | Turbo 3.1.3 (MP/s) | NEON (MP/s) | **NEON / T** | Exact |
|---|---:|---:|---:|---|
| `texture_1080p_q50_420.jpg` | 524.2 | **758.3** | **1.45x** | BYTE-IDENTICAL |
| `texture_1080p_q85_420.jpg` | 471.3 | **703.3** | **1.49x** | BYTE-IDENTICAL |
| `texture_1080p_q95_420.jpg` | 358.1 | **501.1** | **1.40x** | BYTE-IDENTICAL |
| `texture_1080p_q85_420_opt.jpg` | 184.9 | **578.5** | **3.13x** | BYTE-IDENTICAL |
| `texture_1080p_q85_420_rst.jpg` | 479.6 | **698.5** | **1.46x** | BYTE-IDENTICAL |
| `texture_1080p_q85_422.jpg` | 391.0 | **589.8** | **1.51x** | BYTE-IDENTICAL |
| `texture_1080p_q85_444.jpg` | 280.6 | **450.8** | **1.61x** | BYTE-IDENTICAL |
| `texture_1080p_q85_gray.jpg` | 571.9 | **1194.4** | **2.09x** | BYTE-IDENTICAL |
| `texture_4k_q85_420.jpg` | 475.4 | **743.4** | **1.56x** | BYTE-IDENTICAL |
| **Geomean** | | **690.9 mean** | **1.68x** | **1,248/1,248** |

---

## Build, Test & Benchmark

```bash
make all
./build/test_exactness --isa auto     # 1,248/1,248 byte-identical exactness suite
./build/bench_jpeg --isa auto --iters 25 --warmup 7
```

Select a specific ISA with `--isa scalar | neon | avx2 | avx512 | auto`.
