# fjpeg — Ultra-Fast Byte-Exact Baseline JPEG Encoder

`fjpeg` is a zero-dependency C11 (+ hand-tuned x86_64 BMI2/MOVBE & ARM64 AArch64 assembly Huffman) baseline JPEG encoder delivering **1.87x–2.61x single-thread speedup** and up to **10.47x multi-thread speedup** over `libjpeg-turbo 3.1.3` (`JDCT_ISLOW`, RGB24/Grayscale) while producing **100% byte-for-byte identical `.jpg` bitstreams** (`memcmp == 0`, 0-diff quantized DCT coefficients, 0-LSB decoded RGB diff) — including **zero-DRI (`restart_in_rows = 0`) multi-threading** for both standard and 2-pass optimal Huffman encoding.

It includes hand-tuned, runtime-dispatched SIMD backends plus byte-identical multi-threaded encoding across all 4 modes (`rst = 0` & `rst > 0`, standard & optimal Huffman):
- **x86_64 AVX-512** (`avx512f + avx512bw + avx512vl + bmi + bmi2 + movbe`, with automatic runtime **AVX-512 VBMI `vpermt2b`** dispatch on Ice Lake / Zen 4+)
- **x86_64 AVX2** (`avx2 + bmi + bmi2 + movbe + fma`)
- **ARM64 NEON** (Apple Silicon / AArch64 + pure-leaf ARM64 assembly Huffman)
- **Portable C11 Scalar Reference**

---

## Key Algorithmic & Microarchitectural Techniques

1. **Exact 1-Multiply 16-Bit RGB24 → YCbCr (`-128`) Algebraic Identity + Multi-Row Prefetch & Runtime VBMI**
   Using `RG = R - G` and `BG = B - G` together with the exact floor identity $\lfloor(X + 32767)/65536\rfloor = -\lfloor(-X + 32768)/65536\rfloor$ (verified bit-exact across all $256^3 = 16{,}777{,}216$ 24-bit RGB triplets):
   - `Y - 128 = ((19595*RG + 7471*BG + 32768) >> 16) + (G - 128)`
   - `-Cb     = (mulhi_s16(RG, 22118) - BG + 1) >> 1` (single `vpmulhw` / `sqdmulh`, zero 32-bit widening)
   - `-Cr     = (mulhi_s16(BG, 10658) - RG + 1) >> 1`
   - For 4:2:0 and 4:2:2 downsampling, `bias - (-sum)` folds the sign flip for free (`0` extra negations).
   - **Runtime AVX-512 VBMI (`vpermt2b`) dispatch**: Detects CPUID leaf 7 ECX bit 1 and replaces the 11-instruction `vpermt2q + vpshufb + vpord` RGB24 deinterleave with **3× zero-masked `_mm512_maskz_permutex2var_epi8`** on VBMI-capable CPUs while staying Skylake-SP compatible.
   - **Multi-row source prefetching (`+256 B` AVX2, `+384 B` AVX-512)** keeps all 8–16 simultaneous row streams ahead of the hardware stream prefetcher limit on 1080p and 4K frames.

2. **In-Register Fused AVX-512 Color→FDCT & Multi-Block 4×4 Direct ISLOW FDCT + Exact Reciprocal Quantization (`BATCH_MCUS = 8`)**
   - **AVX-512 (In-Register Fused 4:2:0 & 4:2:2)**: Keeps all 8 rows of every 4-block Y quad resident in 8 ZMM registers straight from RGB24 conversion into 4-block parallel 2D FDCT, single-instruction `vpsrlvw` quantization, **2-instruction `vpermt2w` 64-element zigzag**, and **2-instruction `vptestmw` 64-bit `nzmask`** — eliminating 100% of `y_quads` stack stores & reloads (2,048 B/2-MCU eliminated in 4:2:0, 1,024 B/2-MCU in 4:2:2), plus parallel `val_ok` (`|AC| <= 63`) certificate in bit 0 of `nzmask`.
   - **AVX2**: 2 blocks in parallel across 2×128-bit lanes (`AVX2_BATCH_MCUS = 8`), memory-folded `vpmaddwd` 4×4 odd FDCT constants, pre-duplicated 256-bit quant tables (`vpsignw` sign restore), streaming pair-by-pair **10-`vpshufb` 2-block zigzag** (5 shuffles/block) with incremental 1-YMM `val_ok` tracking, and zero-spill 16-pixel memory-folded RGB24 deinterleave.
   - **ARM64 NEON**: 3× `ldr` + `vqtbl3q_u8` RGB deinterleave, **2-block paired NEON Stage 2** (zero-spill sequenced A-then-B FDCT + shared quant table loads `corr/s15_recip/s15_nshift` + shared 14× `zz2_idx` loads + paired `vpaddq_u8` `nzmask` reduction), and `vmaxvq_u16` `val_ok` certificate.
   - **Chroma Zero-Bottom Skip**: Exact `max(|rows 4..7|) < min_bot_corr` fast path skips half of chroma quantization and zigzag on ~85–100% of chroma blocks (joint 2-block check on NEON, 4-block check on AVX-512, 2-block check on AVX2).

3. **Hand-Tuned x86_64 BMI2/MOVBE & ARM64 Assembly Huffman + Compact Pre-Shifted Pass-2 Optimal Emitter**
   - **Hand-tuned x86_64 BMI2/MOVBE (`src/fjpeg_huff_x64.S`) & ARM64 AArch64 (`src/fjpeg_huff_arm64.S`) batch encoders** (System V / AAPCS64 ABI, compile-time `_Static_assert` struct offset verification):
     - **Pure-leaf inlined Y / Chroma / Gray loops**: ZERO `call`/`ret` (`bl`/`ret`) per block, ZERO inner-loop stack spills, `dc` pinned in a register (`r11d` on x86_64, `w29` on ARM64), and **separate branch-predictor histories** for dense Luma vs sparse/0-AC Chroma.
     - Single pre-loop `bits <= 19` guard proves `bits + l01 <= 63` on every 2-symbol pair iteration (zero per-pair overflow checks), inline `(r0 | r1) < 16` ZRL check with out-of-line cold helpers, `blsr` ZF/CF tail dispatch (`movbe` / `rev+str` big-endian stores), and **lazy inter-block EOB flushing** (`bits <= 23` invariant).
   - **Stage-2 `val_ok` certificate (`nzmask & 1`)** + **value-major AC LUT (`ac_lut[((val + 64) << 4) | run]`, pre-offset `ac_mid = ac_lut + 1024`)**: keeps `|val| <= 3` in 384 B (21× smaller L1D footprint) with 6-bit length packing (`(code << 6) | len`).
   - **Compact Token Layout + Pre-Shifted 64-Bit `flat[1024]` + Hand-Tuned Pass-2 ASM (`optimize_coding = 1`)**:
     - Packs `(tbl_id << 8) | sym` in bits `[9:0]` (single `tok & 0x3FF` index) and `extra_bits` in bits `[31:16]`. Because `extra_len == sym & 15` for every JPEG baseline symbol (DC, AC, EOB, ZRL), Pass 2 pre-shifts `ehufco[s] << (s & 15)` and pre-adds `ehufsi[s] + (s & 15)` into `uint64_t flat[1024]` once per frame — eliminating ALL per-token `xlen` extraction, variable shifts, and length additions!
     - Paired with 2-symbol parallel Pass-1 token recording and zero-spill 4-token single-flush Pass-2 assembly (`fjpeg_huff_emit_tokens_fast_bmi2` / `fjpeg_huff_emit_tokens_fast_arm64`, **1.85x faster Pass 2** on M1; **3.5x–4.2x** single-thread, **8.5x–10.5x** multi-thread end-to-end `_opt` speedup!).
   - **Speculative-store SIMD `0xFF` stuffing & fused bit-shifted stitchers**:
     - Unshifted: 64 B/iter AVX-512, 64 B/iter (2× unrolled) AVX2, 32 B/iter (2× unrolled) `vmaxvq_u8 + vshrn_n_u16` NEON.
     - Bit-shifted zero-DRI stitchers: **64 B/iter AVX-512 `vpternlogd 0xE4` + 64-bit `vcmpeqb` mask**, **64 B/iter (2× unrolled) AVX2**, and **32 B/iter (2× unrolled) NEON**.

4. **Byte-Identical Multi-Threaded Encoding — Zero-DRI (`rst = 0`) & DRI (`rst > 0`), Standard & Optimal Huffman**
   - **Hybrid C11 atomic spin-then-sleep persistent thread pool** (`FJPEG_SPIN_ITERS = 64`, `seq_cst` Dekker handshake, 64 B cache-line-padded atomics; zero idle CPU after spin, zero per-frame allocations after warmup).
   - **Zero-DRI Standard Single-Pass (`optimize_coding = 0, restart_in_rows = 0, threads > 1`)**: Every worker encodes its entire MCU-row slice in parallel into an unstuffed raw buffer while saving its first MCU's quantized blocks + exact bit length; the caller emits the 1–6 boundary blocks with exact chained DC predictors and stitches each worker's raw bitstream with the fused 64 B/32 B bit-shifted SIMD `0xFF` stuffer — **100% byte-identical to default single-threaded `libjpeg-turbo` with ZERO restart markers**.
   - **Zero-DRI & DRI 2-Pass Optimal Huffman (`optimize_coding = 1, threads > 1`)**: Pass 1 runs in parallel across per-worker token buffers + local `freq[257]` histograms (fixing up the 1–3 boundary DC tokens when `rst = 0`), merges histograms to build exact canonical tables, and runs **Pass 2 in parallel too** (either direct stuffed slices for `rst > 0`, or unstuffed raw slices + SIMD shifted `0xFF` stitch for `rst = 0`).

---

## Verified Benchmarks vs `libjpeg-turbo 3.1.3`

All runs use paired alternating timing (`turbo`, `fjpeg`, `fjpeg`, `turbo`), `--iters 25 --warmup 7`, pre-allocated output buffers, P-core / CPU0 pinning, `JDCT_ISLOW`, RGB24/Grayscale input, and **100% byte-identical** verification on all 9 benchmark cases plus **1,728/1,728** exhaustive exactness tests per ISA (`1,248` single-thread + `192` MT standard `rst=0 & rst>0` + `288` MT 2-pass optimal `rst=0 & rst>0`, spanning `1x1`..`513x385`, Q=1..100, 4:2:0/4:2:2/4:4:4/gray, `threads = 2, 3, 4, 8`).

### Intel Xeon Skylake-SP (Colab CPU0, Clang 18, AVX2 & AVX-512 vs `libjpeg-turbo 3.1.3`)

| Image | Turbo 3.1.3 (MP/s) | AVX2 (MP/s) | AVX2 / T | AVX-512 (MP/s) | **512 / T** | Exact |
|---|---:|---:|---:|---:|---:|---|
| `texture_1080p_q50_420.jpg` | 300.8–323.8 | 567.0 | **1.75x** | **760.6** | **2.53x** | BYTE-IDENTICAL |
| `texture_1080p_q85_420.jpg` | 254.1–275.1 | 481.4 | **1.75x** | **599.7** | **2.36x** | BYTE-IDENTICAL |
| `texture_1080p_q95_420.jpg` | 192.6–214.2 | 366.8 | **1.71x** | **418.8** | **2.17x** | BYTE-IDENTICAL |
| `texture_1080p_q85_420_opt.jpg` | 119.7–124.8 | 398.1 | **3.19x** | **476.4** | **3.98x** | BYTE-IDENTICAL |
| `texture_1080p_q85_420_rst.jpg` | 254.5–276.4 | 472.8 | **1.71x** | **614.1** | **2.41x** | BYTE-IDENTICAL |
| `texture_1080p_q85_422.jpg` | 198.6–226.0 | 422.4 | **1.87x** | **512.1** | **2.58x** | BYTE-IDENTICAL |
| `texture_1080p_q85_444.jpg` | 155.7–165.9 | 329.4 | **1.99x** | **408.5** | **2.62x** | BYTE-IDENTICAL |
| `texture_1080p_q85_gray.jpg` | 396.6–448.8 | 943.3 | **2.10x** | **1,039.5** | **2.62x** | BYTE-IDENTICAL |
| `texture_4k_q85_420.jpg` | 262.0–285.5 | 509.5 | **1.78x** | **664.1** | **2.53x** | BYTE-IDENTICAL |
| **Geomean (1T)** | | **499.0 mean** | **1.95x** | **610.4 mean** | **2.61x** | **1,728/1,728** |

### AMD EPYC 7B12 Zen 2 (Colab 4C/8T, GCC 13.3, AVX2 1T & Zero-DRI 8T vs `libjpeg-turbo 3.1.3`)

Every multi-threaded run below uses **zero restart markers (`rst = 0`, except `_rst`)** and is **100% byte-identical (`memcmp == 0`)** to default single-threaded `libjpeg-turbo 3.1.3`.

| Image | Turbo 1T (MP/s) | fjpeg 1T (MP/s) | **1T / T** | **fjpeg 8T Zero-DRI (MP/s)** | **8T / T** | Exact |
|---|---:|---:|---:|---:|---:|---|
| `texture_1080p_q50_420.jpg` | 420.6 | **890.0** | **2.12x** | **2,279.7** | **5.53x** | BYTE-IDENTICAL |
| `texture_1080p_q85_420.jpg` | 357.6 | **711.6** | **1.99x** | **2,073.0** | **5.83x** | BYTE-IDENTICAL |
| `texture_1080p_q95_420.jpg` | 280.7 | **519.8** | **1.85x** | **1,543.6** | **5.56x** | BYTE-IDENTICAL |
| `texture_1080p_q85_420_opt.jpg` | 168.2 | **579.5** | **3.44x** | **1,427.3** | **8.51x** | BYTE-IDENTICAL |
| `texture_1080p_q85_420_rst.jpg` | 357.7 | **706.6** | **1.98x** | **2,119.7** | **5.96x** | BYTE-IDENTICAL |
| `texture_1080p_q85_422.jpg` | 287.5 | **628.1** | **2.19x** | **1,912.3** | **6.66x** | BYTE-IDENTICAL |
| `texture_1080p_q85_444.jpg` | 208.7 | **493.7** | **2.37x** | **1,410.8** | **6.82x** | BYTE-IDENTICAL |
| `texture_1080p_q85_gray.jpg` | 548.0 | **1,256.9** | **2.29x** | **3,418.1** | **6.40x** | BYTE-IDENTICAL |
| `texture_4k_q85_420.jpg` | 375.0 | **780.4** | **2.08x** | **2,964.2** | **7.89x** | BYTE-IDENTICAL |
| **Geomean** | | **729.6 mean** | **2.22x** | **2,127.6 mean** | **6.50x** | **1,728/1,728** |

### Apple Silicon M1 (macOS, Clang PGO+LTO, ARM64 NEON + ARM64 ASM Huffman vs `libjpeg-turbo 3.1.3`)

| Image | Turbo 1T (MP/s) | NEON 1T (MP/s) | **1T / T** | Zero-DRI 4T Peak (MP/s) | **4T / T** | Exact |
|---|---:|---:|---:|---:|---:|---|
| `texture_1080p_q50_420.jpg` | 548.9 | **887.7** | **1.62x** | **3,066.7** | **5.52x** | BYTE-IDENTICAL |
| `texture_1080p_q85_420.jpg` | 470.4 | **764.5** | **1.63x** | **2,370.5** | **5.06x** | BYTE-IDENTICAL |
| `texture_1080p_q95_420.jpg` | 362.3 | **543.3** | **1.50x** | **1,861.2** | **4.98x** | BYTE-IDENTICAL |
| `texture_1080p_q85_420_opt.jpg` | 175.2 | **634.7** | **3.62x** | **1,887.6** | **10.47x** | BYTE-IDENTICAL |
| `texture_1080p_q85_420_rst.jpg` | 447.6 | **718.0** | **1.60x** | 1,642.0 | **3.62x** | BYTE-IDENTICAL |
| `texture_1080p_q85_422.jpg` | 390.0 | **661.0** | **1.70x** | 1,468.8 | **3.84x** | BYTE-IDENTICAL |
| `texture_1080p_q85_444.jpg` | 281.0 | **501.4** | **1.78x** | 1,113.7 | **4.11x** | BYTE-IDENTICAL |
| `texture_1080p_q85_gray.jpg` | 564.7 | **1,325.2** | **2.35x** | **2,955.8** | **5.31x** | BYTE-IDENTICAL |
| `texture_4k_q85_420.jpg` | 465.7 | **787.9** | **1.69x** | **1,985.5** | **4.53x** | BYTE-IDENTICAL |
| **Geomean (1T)** | | **758.2 mean** | **1.87x** | | | **1,728/1,728** |

*(In isolated kernel A/B on real `texture_1080p` quantized blocks on M1, the pure-leaf ARM64 assembly Huffman encoder beats Clang C by `+6.8%` at Q50, `+3.5%` at Q85, and `+2.0%` at Q95, and the compact pre-shifted Pass-2 ARM64 assembly emitter is **1.85x faster** than Wave 3 C Pass 2.)*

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
