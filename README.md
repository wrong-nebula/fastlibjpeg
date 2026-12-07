# fjpeg — Ultra-Fast Byte-Exact Baseline JPEG Encoder

`fjpeg` is a zero-dependency C11 (+ hand-tuned x86_64 BMI2/MOVBE assembly Huffman) baseline JPEG encoder delivering **1.85x–2.39x single-thread speedup** and up to **9.68x multi-thread speedup** over `libjpeg-turbo 3.1.3` (`JDCT_ISLOW`, RGB24/Grayscale) while producing **100% byte-for-byte identical `.jpg` bitstreams** (`memcmp == 0`, 0-diff quantized DCT coefficients, 0-LSB decoded RGB diff) — including **zero-DRI (`restart_in_rows = 0`) multi-threading** for both standard and 2-pass optimal Huffman encoding.

It includes hand-tuned, runtime-dispatched SIMD backends plus byte-identical multi-threaded encoding across all 4 modes (`rst = 0` & `rst > 0`, standard & optimal Huffman):
- **x86_64 AVX-512** (`avx512f + avx512bw + avx512vl + bmi + bmi2 + movbe`)
- **x86_64 AVX2** (`avx2 + bmi + bmi2 + movbe + fma`)
- **ARM64 NEON** (Apple Silicon / AArch64)
- **Portable C11 Scalar Reference**

---

## Key Algorithmic & Microarchitectural Techniques

1. **Exact 1-Multiply 16-Bit RGB24 → YCbCr (`-128`) Algebraic Identity + Multi-Row Prefetch**
   Using `RG = R - G` and `BG = B - G` together with the exact floor identity $\lfloor(X + 32767)/65536\rfloor = -\lfloor(-X + 32768)/65536\rfloor$ (verified bit-exact across all $256^3 = 16{,}777{,}216$ 24-bit RGB triplets):
   - `Y - 128 = ((19595*RG + 7471*BG + 32768) >> 16) + (G - 128)`
   - `-Cb     = (mulhi_s16(RG, 22118) - BG + 1) >> 1` (single `vpmulhw` / `sqdmulh`, zero 32-bit widening)
   - `-Cr     = (mulhi_s16(BG, 10658) - RG + 1) >> 1`
   - For 4:2:0 and 4:2:2 downsampling, `bias - (-sum)` folds the sign flip for free (`0` extra negations).
   - **Multi-row source prefetching (`+256 B` AVX2, `+384 B` AVX-512)** keeps all 8–16 simultaneous row streams ahead of the hardware stream prefetcher limit on 1080p and 4K frames.

2. **Multi-Block In-Lane 4×4 Direct ISLOW FDCT & Exact Reciprocal Quantization (`BATCH_MCUS = 8`)**
   - **AVX-512**: 4 blocks in parallel across 4×128-bit lanes (`AVX512_BATCH_MCUS = 8`, zero cross-lane shuffles, zero ZMM spills), single-instruction `vpsrlvw` quantization, **2-instruction `vpermt2w` 64-element zigzag**, **2-instruction `vptestmw` 64-bit `nzmask`**, and parallel `val_ok` (`|AC| <= 63`) certificate in bit 0 of `nzmask`.
   - **AVX2**: 2 blocks in parallel across 2×128-bit lanes (`AVX2_BATCH_MCUS = 8`), memory-folded `vpmaddwd` 4×4 odd FDCT constants, pre-duplicated 256-bit quant tables (`vpsignw` sign restore), streaming pair-by-pair **10-`vpshufb` 2-block zigzag** (5 shuffles/block) with incremental 1-YMM `val_ok` tracking, and zero-spill 16-pixel memory-folded RGB24 deinterleave.
   - **ARM64 NEON**: 3× `ldr` + `vqtbl3q_u8` RGB deinterleave, **2-block paired NEON Stage 2** (zero-spill sequenced A-then-B FDCT + shared quant table loads `corr/s15_recip/s15_nshift` + shared 14× `zz2_idx` loads + paired `vpaddq_u8` `nzmask` reduction), and `vmaxvq_u16` `val_ok` certificate.
   - **Chroma Zero-Bottom Skip**: Exact `max(|rows 4..7|) < min_bot_corr` fast path skips half of chroma quantization and zigzag on ~85–100% of chroma blocks (joint 2-block check on NEON, 4-block check on AVX-512, 2-block check on AVX2).

3. **Hand-Tuned x86_64 BMI2/MOVBE Assembly Huffman & Pure-Leaf Value-Major Out-of-Order Bitwriter**
   - **Hand-tuned x86_64 assembly (`src/fjpeg_huff_x64.S`, System V ABI, compile-time `_Static_assert` offset verification)**:
     - Zero inner-loop stack spills (pins `bitbuf`, `bits`, `raw_ptr`, `ac_zz`, `ac_mid`, `ac_mask`, `m1`, `next_exp`, and `dc` in GPRs).
     - **Zero-branch 35-instruction 2-symbol AC loop (`.Lac_pair_loop_nozrl`)**: a 1-instruction `ac_mask <= 0xFFFF` fast bypass plus an O(1) `no_zrl64` certificate proves zero `run >= 16` gaps across the entire block before entering the loop, and a single pre-loop `bits <= 19` guard proves `bits + l01 <= 63` on every iteration (removing both ZRL and bit-overflow branches from the inner loop).
     - Uses `blsr`'s `ZF`/`CF` flags directly for loop exit and even/odd tail dispatch, `movbe` fused big-endian stores, and **lazy inter-block EOB flushing** (`bits <= 23` block-entry invariant) so all-zero and even-AC blocks skip redundant 8-byte flushes.
   - **Stage-2 `val_ok` certificate (`nzmask & 1`)** + **value-major AC LUT (`ac_lut[((val + 64) << 4) | run]`, pre-offset `ac_mid = ac_lut + 1024`)**: keeps `|val| <= 3` in 384 B (21× smaller L1D footprint) with 6-bit length packing (`(code << 6) | len`).
   - **Speculative-store SIMD `0xFF` stuffing**: 64 B/iter AVX-512, 32 B/iter AVX2, 16 B/iter `vmaxvq_u8 + vshrn_n_u16` NEON, plus **fused bit-shifted SIMD `0xFF` stitchers** (32 B/iter AVX2 `vpsrlw/vpsllw`, 16 B/iter NEON `vshlq_u8`) for zero-DRI multi-threading.
   - **Flat 2-Pass Optimal Huffman (`optimize_coding = 1`)**: `val_ok` compact-token recorder + 4-token single-flush Pass-2 emitter (**~3.1x–3.3x** single-thread, **6.6x–9.7x** multi-thread).

4. **Byte-Identical Multi-Threaded Encoding — Zero-DRI (`rst = 0`) & DRI (`rst > 0`), Standard & Optimal Huffman**
   - **Hybrid C11 atomic spin-then-sleep persistent thread pool** (`FJPEG_SPIN_ITERS = 64`, `seq_cst` Dekker handshake, 64 B cache-line-padded atomics; zero idle CPU after spin, zero per-frame allocations after warmup).
   - **Zero-DRI Standard Single-Pass (`optimize_coding = 0, restart_in_rows = 0, threads > 1`)**: Every worker encodes its entire MCU-row slice in parallel into an unstuffed raw buffer while saving its first MCU's quantized blocks + exact bit length; the caller emits the 1–6 boundary blocks with exact chained DC predictors and stitches each worker's raw bitstream with the fused bit-shifted SIMD `0xFF` stuffer — **100% byte-identical to default single-threaded `libjpeg-turbo` with ZERO restart markers**.
   - **Zero-DRI & DRI 2-Pass Optimal Huffman (`optimize_coding = 1, threads > 1`)**: Pass 1 runs in parallel across per-worker token buffers + local `freq[257]` histograms (fixing up the 1–3 boundary DC tokens when `rst = 0`), merges histograms to build exact canonical tables, and runs **Pass 2 in parallel too** (either direct stuffed slices for `rst > 0`, or unstuffed raw slices + SIMD shifted `0xFF` stitch for `rst = 0`).

---

## Verified Benchmarks vs `libjpeg-turbo 3.1.3`

All runs use paired alternating timing (`turbo`, `fjpeg`, `fjpeg`, `turbo`), pre-allocated output buffers, P-core / CPU0 pinning, `JDCT_ISLOW`, RGB24/Grayscale input, and **100% byte-identical** verification on all 9 benchmark cases plus **1,728/1,728** exhaustive exactness tests per ISA (`1,248` single-thread + `192` MT standard `rst=0 & rst>0` + `288` MT 2-pass optimal `rst=0 & rst>0`, spanning `1x1`..`513x385`, Q=1..100, 4:2:0/4:2:2/4:4:4/gray, `threads = 2, 3, 4, 8`).

### Intel Xeon Skylake-SP (Colab CPU0, Clang 18, AVX2 & AVX-512 vs `libjpeg-turbo 3.1.3`)

| Image | Turbo 3.1.3 (MP/s) | AVX2 (MP/s) | AVX2 / T | AVX-512 (MP/s) | **512 / T** | Exact |
|---|---:|---:|---:|---:|---:|---|
| `texture_1080p_q50_420.jpg` | 302.5–319.8 | 552.0 | **1.73x** | **734.2** | **2.43x** | BYTE-IDENTICAL |
| `texture_1080p_q85_420.jpg` | 267.1–268.8 | 472.5 | **1.76x** | **590.0** | **2.21x** | BYTE-IDENTICAL |
| `texture_1080p_q95_420.jpg` | 205.8–207.9 | 358.2 | **1.72x** | **408.9** | **1.99x** | BYTE-IDENTICAL |
| `texture_1080p_q85_420_opt.jpg` | 118.7–122.0 | 345.5 | **2.91x** | **402.2** | **3.30x** | BYTE-IDENTICAL |
| `texture_1080p_q85_420_rst.jpg` | 262.1–264.9 | 468.2 | **1.77x** | **581.9** | **2.22x** | BYTE-IDENTICAL |
| `texture_1080p_q85_422.jpg` | 215.1–225.1 | 417.5 | **1.85x** | **513.2** | **2.39x** | BYTE-IDENTICAL |
| `texture_1080p_q85_444.jpg` | 153.3–164.2 | 321.0 | **1.95x** | **400.3** | **2.61x** | BYTE-IDENTICAL |
| `texture_1080p_q85_gray.jpg` | 435.7–446.4 | 920.1 | **2.06x** | **1,054.9** | **2.42x** | BYTE-IDENTICAL |
| `texture_4k_q85_420.jpg` | 271.1–290.2 | 509.6 | **1.76x** | **591.4** | **2.18x** | BYTE-IDENTICAL |
| **Geomean (1T)** | | **485.0 mean** | **1.92x** | **586.3 mean** | **2.39x** | **1,728/1,728** |
| **Geomean (2T Zero-DRI)** | | | | **723.7 mean** | **2.90x** | **BYTE-IDENTICAL** |

### AMD EPYC 7B12 Zen 2 (Colab 4C/8T, GCC 13.3, AVX2 1T & Zero-DRI Multi-Thread vs `libjpeg-turbo 3.1.3`)

Every multi-threaded run below uses **zero restart markers (`rst = 0`, except `_rst`)** and is **100% byte-identical (`memcmp == 0`)** to default single-threaded `libjpeg-turbo 3.1.3`.

| Image | Turbo 1T (MP/s) | fjpeg 1T (MP/s) | **1T / T** | fjpeg 2T (MP/s) | fjpeg 4T (MP/s) | **fjpeg 8T (MP/s)** | **Best MT / T** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `texture_1080p_q50_420.jpg` | 401.1 | **845.9** | **2.11x** | 1,277.0 | **1,965.1** | 1,816.3 | **4.97x** |
| `texture_1080p_q85_420.jpg` | 353.9 | **687.0** | **1.94x** | 1,091.7 | **1,576.0** | 1,473.8 | **4.52x** |
| `texture_1080p_q95_420.jpg` | 279.1 | **507.3** | **1.82x** | 809.4 | 1,131.1 | **1,159.7** | **4.34x** |
| `texture_1080p_q85_420_opt.jpg` | 154.3 | **512.3** | **3.32x** | 790.5 | 999.9 | **1,036.5** | **6.62x** |
| `texture_1080p_q85_420_rst.jpg` | 355.6 | **687.6** | **1.93x** | 1,075.9 | **1,630.2** | 1,529.9 | **4.69x** |
| `texture_1080p_q85_422.jpg` | 277.7 | **615.5** | **2.22x** | 930.1 | **1,589.2** | 1,414.4 | **5.65x** |
| `texture_1080p_q85_444.jpg` | 205.9 | **482.9** | **2.35x** | 759.6 | 1,214.9 | **1,227.9** | **6.04x** |
| `texture_1080p_q85_gray.jpg` | 532.4 | **1,199.7** | **2.25x** | 1,696.3 | 2,444.8 | **2,513.5** | **4.97x** |
| `texture_4k_q85_420.jpg` | 365.6 | **746.3** | **2.04x** | 1,147.3 | 2,029.1 | **2,633.9** | **7.10x** |
| **Geomean** | | **698.3 mean** | **2.19x** | **3.39x** | **5.16x** | **1,645.1 mean** | **5.20x** |

### Apple Silicon M1 (macOS, Clang, ARM64 NEON 1T & 4T vs `libjpeg-turbo 3.1.3`)

| Image | Turbo 1T (MP/s) | NEON 1T (MP/s) | **1T / T** | NEON 4T (MP/s) | **4T / T** | Exact |
|---|---:|---:|---:|---:|---:|---|
| `texture_1080p_q50_420.jpg` | 562.8 | **920.4** | **1.64x** | **3,002.7** | **5.27x** | BYTE-IDENTICAL |
| `texture_1080p_q85_420.jpg` | 474.9 | **777.2** | **1.64x** | **2,364.6** | **4.92x** | BYTE-IDENTICAL |
| `texture_1080p_q95_420.jpg` | 381.1 | **594.1** | **1.56x** | **1,991.9** | **5.16x** | BYTE-IDENTICAL |
| `texture_1080p_q85_420_opt.jpg` | 185.9 | **600.8** | **3.23x** | **1,829.4** | **9.68x** | BYTE-IDENTICAL |
| `texture_1080p_q85_420_rst.jpg` | 451.9 | **714.9** | **1.58x** | **2,597.1** | **5.45x** | BYTE-IDENTICAL |
| `texture_1080p_q85_422.jpg` | 385.1 | **655.9** | **1.70x** | **2,279.9** | **5.80x** | BYTE-IDENTICAL |
| `texture_1080p_q85_444.jpg` | 286.8 | **497.8** | **1.74x** | **1,756.7** | **6.04x** | BYTE-IDENTICAL |
| `texture_1080p_q85_gray.jpg` | 575.9 | **1,352.0** | **2.35x** | **4,507.8** | **7.81x** | BYTE-IDENTICAL |
| `texture_4k_q85_420.jpg` | 484.8 | **812.6** | **1.68x** | **1,813.0** | **3.86x** | BYTE-IDENTICAL |
| **Geomean** | | **769.5 mean** | **1.85x** | **2,460.4 mean** | **5.80x** | **1,728/1,728** |

*(Note: 4T M1 table measured with `restart_in_rows = 1` for non-opt and `restart_in_rows = 0` for `_opt`; zero-DRI `restart_in_rows = 0` uses the 16 B/iter NEON bit-shifted `0xFF` stitcher with identical byte-exact output.)*

---

## Build, Test & Benchmark

```bash
make all                                   # Standard -O3 build
make pgo                                   # Profile-Guided Optimization + LTO (GCC or Clang)
./build/test_exactness --isa auto          # 1,248 ST + 192 MT std + 288 MT opt byte-identical tests
./build/bench_jpeg --isa auto --iters 25 --warmup 7
./build/bench_jpeg --isa auto --threads 4 --iters 25 --warmup 7
```

Select a specific ISA with `--isa scalar | neon | avx2 | avx512 | auto`, pass `TURBO_PREFIX=/path/to/libjpeg-turbo` to link against a custom `libjpeg-turbo` build, and enable byte-identical multi-threading with `--threads N` (API: `params.threads = N;`, works with both `restart_in_rows = 0` and `restart_in_rows > 0`, and both `optimize_coding = 0` and `optimize_coding = 1`).
