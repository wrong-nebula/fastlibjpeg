# fastlibjpeg

**fastlibjpeg** (`fjpeg`) is a zero-dependency C11 + SIMD + hand-tuned assembly baseline JPEG encoder that delivers **1.87x–2.61x single-thread** and up to **10.47x multi-thread** speedups over `libjpeg-turbo 3.1.3` (`JDCT_ISLOW`) while producing **100% byte-for-byte identical `.jpg` bitstreams** (`memcmp == 0`, 0-diff quantized DCT coefficients, 0-LSB decoded RGB diff) — including **zero-DRI (`restart_in_rows = 0`) multi-threading** for both standard and 2-pass optimal Huffman encoding.

It supports packed 8-bit `RGB24`, `BGR24`, `RGBA`/`RGBX`, `BGRA`/`BGRX`, and `GRAY8` inputs (with native SIMD loaders across every backend), `4:2:0` / `4:2:2` / `4:4:4` / `GRAY` subsampling, custom 8-bit quantization tables, custom `APP0..APP15` / `COM` marker injection (Exif, ICC, XMP, IPTC, comments), and both MCU-row-aligned and arbitrary MCU restart intervals (`1..65,535`).

The library core (`include/fjpeg.h` + `src/`) has **zero external library dependencies** (only the test oracle and benchmark harness link against `libjpeg-turbo` for byte-exact verification and timing). It ships with runtime-dispatched backends:

- **x86_64 AVX-512** (`avx512f + avx512bw + avx512vl + bmi + bmi2 + movbe + fma`, with automatic runtime **AVX-512 VBMI `vpermt2b`** dispatch on Ice Lake / Zen 4+)
- **x86_64 AVX2** (`avx2 + bmi + bmi2 + movbe + fma`)
- **ARM64 NEON** (Apple Silicon & AArch64 + pure-leaf ARM64 assembly Huffman)
- **Portable C11 Scalar Reference**

---

## Verified Benchmarks vs `libjpeg-turbo 3.1.3`

All measurements use paired alternating timing (`turbo`, `fjpeg`, `fjpeg`, `turbo`), `--iters 25 --warmup 7`, pre-allocated output buffers for both encoders (zero per-frame `malloc`), core pinning (`CPU0` on Linux, P-core QoS on macOS), `JDCT_ISLOW`, RGB24 / 8-bit Grayscale input, and **100% byte-identical (`memcmp == 0`)** verification on every benchmark case plus **2,739/2,739** exhaustive exactness tests per ISA.

### Intel Xeon Skylake-SP (Linux x86_64, CPU0, Clang 18, AVX2 & AVX-512 1T)

| Workload | Turbo 3.1.3 (MP/s) | AVX2 1T (MP/s) | AVX2 / T | AVX-512 1T (MP/s) | **512 / T** | Exactness |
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
| **Geomean (1T)** | | **499.0 mean** | **1.95x** | **610.4 mean** | **2.61x** | **2,739/2,739** |

*(With `make pgo`, Xeon AVX-512 reaches **4.23x** on `_opt` and up to **1,098 MP/s** on grayscale.)*

### AMD EPYC 7B12 Zen 2 (Linux x86_64, 4C/8T, GCC 13.3, AVX2 1T & Zero-DRI 8T)

Every multi-threaded run below uses **zero restart markers (`rst = 0`, except `_rst`)** and produces output **100% byte-identical** to default single-threaded `libjpeg-turbo 3.1.3`.

| Workload | Turbo 1T (MP/s) | fjpeg 1T (MP/s) | **1T / T** | **fjpeg 8T Zero-DRI (MP/s)** | **8T / T** | Exactness |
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
| **Geomean** | | **729.6 mean** | **2.22x** | **2,127.6 mean** | **6.50x** | **2,739/2,739** |

### Apple Silicon M1 (macOS ARM64, Clang PGO+LTO, NEON + ARM64 ASM Huffman)

| Workload | Turbo 1T (MP/s) | NEON 1T (MP/s) | **1T / T** | **Zero-DRI 4T Peak (MP/s)** | **4T / T** | Exactness |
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
| **Geomean (1T)** | | **758.2 mean** | **1.87x** | | | **2,739/2,739** |

*(In isolated kernel A/B on real `texture_1080p` quantized blocks on M1, the pure-leaf ARM64 assembly Huffman encoder beats Clang C by `+6.8%` at Q50, `+3.5%` at Q85, and `+2.0%` at Q95, while the compact pre-shifted Pass-2 ARM64 assembly emitter runs **1.85x faster** than the C Pass-2 emitter.)*

---

## Methodology

`fastlibjpeg` was built through disciplined, measurement-driven engineering across four iterative optimization waves rather than ad-hoc micro-tweaking.

### 1. Exactness-First Invariant (Zero-Tolerance Oracle)
Every optimization — whether a fixed-point algebraic rewrite, a register-level assembly refactor, or a lock-free multi-threaded bitstream stitcher — had to pass `tests/test_exactness` with **zero tolerance**:
- **Bit-exact color conversion proof**: The 1-multiply RGB→YCbCr algebraic identity was exhaustively verified against `libjpeg-turbo`'s integer `JDCT_ISLOW` color tables across all `256^3 = 16,777,216` possible RGB24 triplets.
- **Exhaustive quantization reciprocal proof**: Every possible 8-bit baseline quantizer divisor `q = 1..255` (plus all 100 IJG quality levels) is verified across all `[-12000..12000]` FDCT outputs for scalar u16, AVX2 scale, and NEON Q15 reciprocals.
- **2,739-case full-pipeline oracle per ISA** (`scalar`, `neon`, `avx2`, `avx512`, strictly failing on any `memcmp != 0` or unsupported `--isa`):
  - `1,248` single-thread cases covering odd and boundary dimensions (`1x1`..`193x129`), `Q=1..100` samples, all 4 subsampling modes, standard & 2-pass optimal Huffman, and `restart_in_rows = 0, 1`.
  - `300` full quality sweep cases testing **every quality value `Q = 1..100`** across 4:2:0, 4:4:4, and GRAY (standard & optimal).
  - `63` extended pixel format cases (`BGR24`, `RGBA`, `BGRA` with tight & padded custom strides, ST & Zero-DRI MT).
  - `24` custom 8-bit quantization table cases (all-1, all-255, mixed custom/standard, and quant cache switchback).
  - `8` custom `APP1`/`APP2`/`APP13`/`COM` marker injection + `omit_jfif` cases (ST & MT).
  - `616` arbitrary MCU `restart_interval` cases (`1..65,535`, non-row-aligned & row-aligned, ST & MT, standard & optimal).
  - `192` multi-threaded standard cases + `288` multi-threaded 2-pass optimal cases (`threads = 2, 3, 4, 8`, `rst = 0` & `rst > 0`, up to `513x385`).
  - Plus dedicated spec-validation & canary-overflow tests rejecting dimensions `> 65,535`, DRI overflows (`restart_in_rows * mcus_x > 65,535` and `INT_MAX`), invalid strides/enums/markers, and zero quantizers.
  - Every single encoding test strictly enforces **100% byte-for-byte identical output** (`memcmp == 0`) against `libjpeg-turbo`.

### 2. Controlled Paired Benchmarking
To avoid frequency-scaling drift and cache-state bias:
- **ABBA Paired Interleaving**: Every iteration runs `turbo → fjpeg → fjpeg → turbo` (`--iters 25 --warmup 7`) inside the same thermal window and reports medians/geomeans.
- **Apples-to-Apples Buffers**: Both `libjpeg-turbo` (`jpeg_mem_dest` into a pre-allocated buffer) and `fjpeg` (reusable `fjpeg_ctx_t` scratch workspace) run with zero per-frame `malloc` overhead.
- **Realistic Photographic Procedural Workload**: `bench/bench_jpeg.c` synthesizes deterministic `1920x1080` and `3840x2160` frames combining smooth gradients, 4-octave value noise, sharp high-contrast geometric ridges, and fine micro-texture so compressed bits-per-pixel, AC run-length distributions, and Huffman branch behavior mirror real photography.

### 3. Bottleneck-Driven Wave Progression & Assembly Auditing
Built-in stage timing (`-DFJPEG_ENABLE_PROFILE` measuring `color`, `dct_quant`, `huff`, `stuff`, and `opt_pass2` independently) guided each wave to the true remaining critical path:
1. **Wave 1 (Exact Scalar + SIMD Foundations)**: Exact scalar reference, 1-multiply RGB→YCbCr identity, 4×4 direct ISLOW FDCT + exact reciprocal quantization, batched MCU strips, and baseline NEON / AVX2 / AVX-512 backends.
2. **Wave 2 (Cache Footprint & Register Pressure)**: Value-major 6-bit AC Huffman LUT (21× smaller hot L1D footprint), `val_ok` Stage-2 certificate, SIMD register-spill audits (inspecting compiled assembly to eliminate stack reloads), and restart-based multi-threading.
3. **Wave 3 (Assembly Huffman & Zero-DRI Parallelism)**: Hand-written x86_64 BMI2/MOVBE Huffman assembly, 2-block paired NEON Stage 2, `BATCH_MCUS = 8` strip amortization, multi-row source prefetch, byte-identical zero-DRI (`rst = 0`) multi-threading for both standard and optimal modes, and PGO+LTO support.
4. **Wave 4 (Cross-Stage Fusion & Pure-Leaf ASM)**: In-register fused AVX-512 Color→FDCT (eliminating 100% of `y_quads` stack stores/reloads), runtime AVX-512 VBMI `vpermt2b` dispatch, pure-leaf inlined Y/Chroma/Gray assembly loops on both x86_64 and ARM64, compact pre-shifted 64-bit `flat[1024]` Pass-2 ASM optimal emitter, and 64B/32B fused bit-shifted SIMD `0xFF` stitching.

### 4. Empirical Ablations — What Was Tested and Rejected
Every proposed optimization was A/B tested on real hardware across Intel Skylake-SP, AMD Zen 2, and Apple M1. Changes that regressed *any* target microarchitecture or failed to clear measurement noise were discarded:

| Idea Tested | Hypothesis | Observed Result & Reason Rejected |
|---|---|---|
| **4-symbol quad AC combining in Huffman ASM** | Combine 4 AC symbols into one 64-bit shift per iteration | Regressed Q50/Q85 on AMD Zen 2 (op-cache pressure) and Apple M1 (extra serial mask extraction & tail branch mispredicts). 2-symbol pairing won across all qualities. |
| **Pre-loop `no_zrl64` bitmask certificate** | Pre-scan `nzmask` for run ≥ 16 before the AC loop | After Y/Chroma loops were inlined with pinned DC registers, an inline `(r0 \| r1) < 16` check beat pre-scanning on Xeon, EPYC, and M1. |
| **Shared `call`/`bl` single-block Huffman subroutine** | Shrink I-cache footprint by sharing one block encoder across Y and Cb/Cr | Hurt branch prediction: dense Luma blocks and sparse/zero-AC Chroma blocks aliased in the BPU. Separate pure-leaf inlined Y and Chroma loops eliminated both `call`/`ret` overhead and branch aliasing. |
| **Dense-pair AC LUT (`pair00`/`pair01`)** | Look up two consecutive zero-run AC values in one table read | Extra table footprint polluted L1D and added branch overhead on sparse blocks; value-major 1-symbol LUT with 2-symbol shift combining was faster. |
| **Luma zero-bottom skip** | Skip bottom-half FDCT/quantization on Luma like Chroma | Too rarely triggered on textured Luma blocks (unlike ~85–100% of Chroma blocks); branch mispredict cost exceeded savings. |
| **`bswap + mov` vs `movbe` on x86_64** | Test whether `bswap` + store outperforms `movbe` | `movbe` saved uops and register pressure on both Skylake-SP and Zen 2. |
| **Long thread-pool spin (`SPIN_ITERS = 4000`)** | Reduce wake latency between back-to-back frames | Burned SMT/thermal budget and regressed sustained throughput; `SPIN_ITERS = 64` hit the sweet spot before futex/condvar sleep. |
| **Software prefetch on Apple M1** | Prefetch RGB rows ahead like x86_64 | Measured `0.999x` (neutral/slight drag) because M1's hardware stride prefetcher already tracks multi-row streams cleanly; kept enabled on x86_64 only (`+256 B` AVX2, `+384 B` AVX-512). |

---

## Pipeline Architecture & Core Techniques

```
RGB24 / Grayscale Frame
   │
   ▼  [Stage 1: Color Convert + Subsample]
   │  • Exact 1-multiply 16-bit RGB → (Y-128, -Cb, -Cr)
   │  • Runtime AVX-512 VBMI vpermt2b (3 inst) / AVX2 / NEON vqtbl3q deinterleave
   │  • Sign-folded 4:2:0 & 4:2:2 downsampling (0 extra negations)
   │  • AVX-512 4:2:0 / 4:2:2: Y stays LIVE IN ZMM REGISTERS straight into Stage 2!
   │
   ▼  [Stage 2: 2D ISLOW FDCT + Exact Reciprocal Quant + Zigzag + Certificates]
   │  • Batched strips (BATCH_MCUS = 8) to keep L1D hot
   │  • 4×4 even/odd direct FMA/vpmaddwd ISLOW FDCT (4-blk AVX-512, 2-blk AVX2/NEON)
   │  • Exact shift-free / reciprocal quantization + Chroma zero-bottom skip
   │  • Fast SIMD zigzag + 64-bit nzmask + parallel val_ok (|AC| <= 63) certificate in bit 0
   │
   ▼  [Stage 3: Pure-Leaf Assembly Huffman OR 2-Pass Compact Optimal Tokens]
   │  • Standard: pure-leaf inlined Y/Chroma/Gray x86_64 BMI2 & ARM64 ASM
   │    - Value-major 6-bit AC LUT (384 B hot core for |val| <= 3)
   │    - 2-symbol pair combining, zero per-pair overflow checks, lazy EOB flush
   │  • Optimal (optimize_coding = 1):
   │    - Pass 1: 2-symbol parallel compact 32-bit tokens + local freq[257] histograms
   │    - Pass 2: Pre-shifted 64-bit flat[1024] table + 4-token single-flush ASM emitter
   │
   ▼  [Stage 4: Speculative SIMD 0xFF Stuffing & Zero-DRI Bit-Shifted Stitching]
      • Single-thread / DRI: 64 B/iter AVX-512, 64 B/iter AVX2, 32 B/iter NEON stuffer
      • Zero-DRI MT (rst = 0, threads > 1): parallel unstuffed slice encoding, exact
        boundary DC fixup, fused 64B/32B bit-shifted SIMD 0xFF stitch → BYTE-IDENTICAL .jpg
```

### Pillar 1 — Exact 1-Multiply 16-Bit RGB24 → YCbCr Algebra & VBMI Deinterleave
Conventional encoders widen RGB pixels to 32-bit integers and execute 3 multiplies per channel (9 multiplies per pixel) to match `libjpeg-turbo`'s rounding. By rewriting in terms of `RG = R - G` and `BG = B - G` and applying the exact integer floor identity `floor((X + 32767) / 65536) == -floor((-X + 32768) / 65536)`:

- `Y - 128 = ((19595 * RG + 7471 * BG + 32768) >> 16) + (G - 128)`
- `-Cb     = (mulhi_s16(RG, 22118) - BG + 1) >> 1` *(single 16-bit `vpmulhw` / `sqdmulh`, zero 32-bit widening)*
- `-Cr     = (mulhi_s16(BG, 10658) - RG + 1) >> 1` *(single 16-bit `vpmulhw` / `sqdmulh`, zero 32-bit widening)*

For 4:2:0 and 4:2:2 chroma downsampling, computing `bias - (-sum)` folds the negation directly into the rounding bias for **zero extra instructions**. On x86_64 CPUs supporting **AVX-512 VBMI** (detected via CPUID leaf 7 ECX bit 1), the 11-instruction `vpermt2q + vpshufb + vpord` RGB24 deinterleave is dynamically replaced with **3× zero-masked `_mm512_maskz_permutex2var_epi8`** instructions while maintaining full Skylake-SP compatibility. Multi-row source prefetching (`+256 B` AVX2, `+384 B` AVX-512) keeps all 8–16 simultaneous row pointers ahead of the x86 hardware stream prefetcher limit on 1080p and 4K frames.

### Pillar 2 — In-Register Fused AVX-512 Color→FDCT & Batched 4×4 Direct ISLOW FDCT
- **In-Register Fused AVX-512 (4:2:0 & 4:2:2)**: Keeps all 8 rows of every 4-block Y quad resident in 8 ZMM registers straight from RGB24 conversion into 4-block parallel 2D FDCT, single-instruction `vpsrlvw` quantization, **2-instruction `vpermt2w` 64-element zigzag**, and **2-instruction `vptestmw` 64-bit `nzmask`** — eliminating **100% of `y_quads` stack stores and reloads** (2,048 B/2-MCU eliminated in 4:2:0; 1,024 B/2-MCU in 4:2:2). Cold odd-width edge tails are outlined into `FJPEG_NOINLINE` helpers to keep the hot loop nearly spill-free.
- **AVX2**: Processes 2 blocks in parallel across 2×128-bit lanes (`AVX2_BATCH_MCUS = 8`), folds 4×4 odd FDCT constants directly into `vpmaddwd` memory operands, uses pre-duplicated 256-bit quantization tables (`vpsignw` sign restore), performs streaming pair-by-pair **10-`vpshufb` 2-block zigzag** (5 shuffles/block) with incremental 1-YMM `val_ok` tracking, and deinterleaves 16 RGB24 pixels with zero spills.
- **ARM64 NEON**: Uses 3× `ldr` + `vqtbl3q_u8` RGB deinterleave and a **2-block paired Stage 2** (zero-spill sequenced A-then-B FDCT + shared quantization table loads + shared 14× `zz2_idx` loads + paired `vpaddq_u8` `nzmask` reduction + `vmaxvq_u16` `val_ok` certificate).
- **Chroma Zero-Bottom Skip**: An exact `max(|rows 4..7|) < min_bot_corr` fast path skips half of chroma quantization and zigzag on ~85–100% of chroma blocks (joint 4-block check on AVX-512, 2-block check on AVX2 and NEON).
- **Zero-Cost `val_ok` Certificate**: Because `nzmask` bit 0 represents DC (which is always encoded separately), Stage 2 stores the `(|AC| <= 63)` certificate in `nzmask & 1`, allowing Stage 3 to skip per-coefficient range checks on ~99% of blocks.

### Pillar 3 — Pure-Leaf Assembly Huffman & Compact Pre-Shifted Pass-2 Optimal Emitter
- **Hand-Tuned x86_64 BMI2/MOVBE (`src/fjpeg_huff_x64.S`) & ARM64 AArch64 (`src/fjpeg_huff_arm64.S`)**:
  - Compile-time `_Static_assert` checks guarantee struct layout invariants between C and assembly.
  - **Pure-leaf inlined Y / Chroma / Gray loops**: zero `call`/`ret` (`bl`/`ret`) per block, zero inner-loop stack spills, `dc` pinned in a dedicated register (`r11d` on x86_64, `w29` on ARM64), and dedicated branch-predictor state for dense Luma vs sparse Chroma.
  - A single pre-loop `bits <= 19` guard proves `bits + l01 <= 63` on every 2-symbol pair iteration (zero per-pair overflow checks), paired with an inline `(r0 | r1) < 16` ZRL check, out-of-line cold ZRL/large-value helpers, `blsr` ZF/CF tail dispatch (`movbe` / `rev+str` big-endian stores), and **lazy inter-block EOB flushing** (`bits <= 23` invariant).
- **Value-Major 6-Bit AC LUT**: Indexing `ac_lut[((val + 64) << 4) | run]` (with pre-offset pointer `ac_mid = ac_lut + 1024`) packs all frequent small coefficients `|val| <= 3` into **384 bytes** (21× smaller L1D footprint than run-major indexing), with 6-bit length packing `(code << 6) | len`.
- **Pre-Shifted 64-Bit `flat[1024]` Optimal Pass 2 (`optimize_coding = 1`)**:
  - Pass 1 records compact 32-bit tokens (`(tbl_id << 8) | sym` in bits `[9:0]`, `extra_bits` in bits `[31:16]`) using 2-symbol parallel extraction.
  - Exploiting the JPEG baseline invariant that `extra_len == (sym & 15)` for *every* symbol (DC, AC, EOB, and ZRL), Pass 2 pre-computes `flat[idx] = ((ehufco[s] << (s & 15)) << 6) | (ehufsi[s] + (s & 15))` once per frame (8 KB in L1D).
  - The 4-token single-flush Pass-2 assembly emitter (`fjpeg_huff_emit_tokens_fast_bmi2` / `fjpeg_huff_emit_tokens_fast_arm64`) then emits each token with a single table lookup, OR with `extra_bits`, and shift — completely eliminating per-token `xlen` extraction, variable shifts, and length additions (**3.44x–4.23x** 1T and **8.51x–10.47x** MT end-to-end `_opt` speedup).

### Pillar 4 — Speculative SIMD `0xFF` Stuffing & Byte-Identical Zero-DRI Multi-Threading
- **Speculative-Store SIMD `0xFF` Stuffing**: Because `0xFF` bytes appear in < 0.4% of entropy-coded data, the stuffer speculatively copies 64 B/iter (AVX-512, 2× unrolled AVX2) or 32 B/iter (2× unrolled NEON `vmaxvq_u8 + vshrn_n_u16`) directly into the output buffer and only takes the scalar stuffing path when a `0xFF` mask is non-zero.
- **Hybrid C11 Atomic Spin-Then-Sleep Thread Pool**: Persistent workers owned by `fjpeg_ctx_t` use 64-byte cache-line-padded atomics and a `seq_cst` Dekker handshake (`FJPEG_SPIN_ITERS = 64`), giving sub-microsecond wakeups on active bursts with zero idle CPU usage and zero per-frame allocations.
- **Zero-DRI Standard Multi-Threading (`optimize_coding = 0, restart_in_rows = 0, threads > 1`)**:
  1. Each worker encodes its entire MCU-row slice in parallel into an unstuffed raw bitstream, assuming `DC = 0` for its first MCU while saving its first MCU's quantized blocks + exact starting bit count.
  2. When workers finish, the caller re-encodes only the 1–6 boundary blocks of each slice using the exact chained DC predictors from the previous slice, then stitches each slice's remaining raw bits with a **fused bit-shifted SIMD `0xFF` stuffer** (64 B/iter AVX-512 `vpternlogd 0xE4` + 64-bit `vcmpeqb`, 64 B/iter AVX2, 32 B/iter NEON).
  3. Result: **100% byte-identical** to default single-threaded `libjpeg-turbo` with **zero restart markers** (`DRI`) added.
- **Zero-DRI & DRI 2-Pass Optimal Multi-Threading (`optimize_coding = 1, threads > 1`)**: Pass 1 runs in parallel into per-worker token buffers and local `freq[257]` histograms (patching only the 1–3 boundary DC tokens when `rst = 0`), merges histograms to build exact canonical Huffman tables, and runs **Pass 2 in parallel too** across all threads before final concatenation or shifted SIMD stitching.

---

## Repository Layout

| File | Role |
|---|---|
| `include/fjpeg.h` | Public C11 API (`fjpeg_encode`, `fjpeg_ctx_t`, `fjpeg_params_t`, ISA queries, profiler struct) |
| `src/fjpeg_internal.h` | Shared internal structures, compile-time ASM offset asserts, quantization & Huffman tables |
| `src/fjpeg_core.c` | Frame header/marker writer, quantization setup, scalar reference backend, thread pool, zero-DRI MT orchestrator & shifted SIMD stitchers |
| `src/fjpeg_huff.c` | Huffman LUT builder, canonical 2-pass optimal table generator, C fallback encoders & Pass-2 token emitter |
| `src/fjpeg_huff_inline.h` | Shared inline bit-buffer & token helpers |
| `src/fjpeg_huff_x64.S` | Hand-tuned x86_64 BMI2/MOVBE pure-leaf Huffman & 4-token Pass-2 optimal assembly |
| `src/fjpeg_huff_arm64.S` | Hand-tuned ARM64 AArch64 pure-leaf Huffman & 4-token Pass-2 optimal assembly |
| `src/fjpeg_avx512.c` | x86_64 AVX-512 backend (fused Color→FDCT, runtime VBMI `vpermt2b`, 64 B/iter `0xFF` stuffer & stitcher) |
| `src/fjpeg_avx2.c` | x86_64 AVX2 backend (2-block parallel FDCT/quant, 10-`vpshufb` zigzag, 64 B/iter `0xFF` stuffer & stitcher) |
| `src/fjpeg_neon.c` | ARM64 NEON backend (`vqtbl3q_u8` RGB deinterleave, 2-block paired Stage 2, 32 B/iter `0xFF` stuffer & stitcher) |
| `tests/test_exactness.c` | 2,739-case exhaustive exactness + validation oracle vs `libjpeg-turbo` (0-diff DCT + strict `memcmp == 0`) |
| `bench/bench_jpeg.c` | Paired ABBA benchmark suite across 9 1080p/4K profiles vs `libjpeg-turbo` |
| `Makefile` | Portable macOS/Linux build with `all`, `pgo` (GCC & Clang PGO+LTO), `test`, and `bench` targets |

---

## Quick Start & Public C API

### Embedding the Library
Compile the core C and architecture-specific files in `src/` with `-Iinclude -Isrc -O3 -std=c11 -pthread` (no external library dependencies required):
- **All platforms**: `src/fjpeg_core.c`, `src/fjpeg_huff.c`
- **x86_64**: add `src/fjpeg_avx2.c` (`-mavx2 -mbmi -mbmi2 -mmovbe -mfma`), `src/fjpeg_avx512.c` (`-mavx512f -mavx512bw -mavx512vl -mbmi -mbmi2 -mmovbe -mfma`), and `src/fjpeg_huff_x64.S`
- **ARM64 / AArch64**: add `src/fjpeg_neon.c` and `src/fjpeg_huff_arm64.S`

### Minimal Usage Example

```c
#include "fjpeg.h"
#include <stdlib.h>
#include <stdio.h>

int encode_frame(const uint8_t *rgb24, int width, int height) {
    fjpeg_params_t params;
    fjpeg_default_params(&params);
    params.quality          = 85;
    params.subsamp          = FJPEG_SUBSAMP_420;  /* 420, 422, 444, or GRAY */
    params.pixfmt           = FJPEG_PIXFMT_RGB24; /* AUTO, RGB24, BGR24, RGBA, BGRA, or GRAY8 */
    params.optimize_coding  = 0;                  /* 1 for 2-pass optimal Huffman */
    params.restart_in_rows  = 0;                  /* 0 = zero-DRI, >0 = DRI every N MCU rows */
    params.restart_interval = 0;                  /* or 1..65535 = DRI every N MCUs */
    params.threads          = 4;                  /* 1 = ST, >1 = byte-identical MT */
    params.isa              = FJPEG_ISA_AUTO;     /* runtime SIMD dispatch */
    /* Optional: params.custom_qtable_luma / custom_qtable_chroma (64-byte natural order, 1..255) */
    /* Optional: params.markers / num_markers / omit_jfif (inject Exif APP1, ICC APP2, COM, etc.) */

    /* Reusable context: create once, reuse across frames with zero per-frame malloc */
    fjpeg_ctx_t *ctx = fjpeg_ctx_create();
    size_t out_cap   = fjpeg_max_output_size(width, height, params.subsamp);
    uint8_t *out_buf = (uint8_t *)malloc(out_cap);
    size_t out_size  = 0;

    int rc = fjpeg_encode(ctx, rgb24, width, height, width * 3,
                          &params, out_buf, out_cap, &out_size);
    if (rc == 0) {
        printf("Encoded %zu bytes using %s\n", out_size, fjpeg_isa_name(fjpeg_best_isa()));
    }

    free(out_buf);
    fjpeg_ctx_destroy(ctx);
    return rc;
}
```

---

## Build, Test & Benchmark

Building the test oracle and benchmark binaries requires `libjpeg-turbo` headers and library (auto-detected via `pkg-config` or Homebrew on macOS, or passed explicitly via `TURBO_PREFIX`).

```bash
# Standard -O3 build
make all

# Profile-Guided Optimization + LTO (auto-detects GCC or Clang)
make pgo

# Exhaustive 2,739-case exactness & spec-validation suite per ISA
./build/test_exactness --isa auto

# Single-thread and Zero-DRI multi-thread benchmarks vs libjpeg-turbo
./build/bench_jpeg --isa auto --iters 25 --warmup 7
./build/bench_jpeg --isa auto --threads 4 --iters 25 --warmup 7

# Custom libjpeg-turbo installation prefix (Linux)
make TURBO_PREFIX=/path/to/libjpeg-turbo all
```

### CLI Options
- `--isa auto | scalar | neon | avx2 | avx512` — force a specific ISA backend for testing or benchmarking.
- `--threads N` — enable byte-identical multi-threaded encoding across all modes (`rst = 0` and `rst > 0`, standard and 2-pass optimal).
- `EXTRA_CFLAGS="-DFJPEG_ENABLE_PROFILE"` — enable per-stage timing breakdown accessible via `fjpeg_get_last_profile()`.

---

## Scope & Limitations

`fastlibjpeg` is a specialized high-throughput baseline JPEG encoder, not a full general-purpose JPEG codec:

- **Supported**:
  - **Encoding only** — baseline sequential DCT JPEG (`SOF0`, 8-bit sample precision, single interleaved scan)
  - **Dimensions**: `1..65,535` pixels per axis (strictly validated against the 16-bit `SOF0` limit)
  - **Input pixel formats**: packed 8-bit `RGB24`, `BGR24`, `RGBA`/`RGBX`, `BGRA`/`BGRX` (4th channel ignored), and `GRAY8`, with arbitrary non-negative padded row strides
  - **Subsampling**: `4:2:0`, `4:2:2`, `4:4:4`, and `GRAY`
  - **Quantization**: IJG quality scaling (`1..100`) and optional custom 8-bit quantization tables (`1..255`, natural row-major order, independently configurable for Luma and Chroma)
  - **Entropy coding**: Annex K standard Huffman and 2-pass canonical optimal Huffman
  - **Restart markers (`DRI` / `RST0`–`RST7`)**: both MCU-row-aligned (`restart_in_rows`) and arbitrary MCU intervals (`restart_interval = 1..65,535`), strictly range-checked against the 16-bit `DRI` limit, with `gcd`-aligned parallelization in multi-threaded mode
  - **Framing & metadata**: default JFIF 1.01 `APP0` header (optional via `omit_jfif`) plus arbitrary raw `APP0..APP15` and `COM` marker segment injection (Exif, ICC profiles, XMP, IPTC, comments)
  - **Threading**: single-threaded and byte-identical multi-threaded encoding across both `DRI = 0` (zero-DRI) and `DRI > 0`
- **Not included**:
  - Decoding (encode-only API)
  - Progressive (`SOF2`), extended 12-bit (`SOF1`), lossless (`SOF3`), hierarchical, or arithmetic coding (`SOF9`–`SOF15`)
  - CMYK/YCCK, planar or raw YCbCr input, non-interleaved/multi-scan color encoding, custom user-supplied Huffman tables, abbreviated datastreams, or streaming/scanline-by-scanline encoding
  - Separate JPEG-family standards (JPEG-LS, JPEG 2000, JPEG XR, JPEG XL, etc.)
  - Formal ISO/IEC 10918-2 compliance certification (verification is against `libjpeg-turbo` as a byte-exact reference oracle)

---

## License

Released under the [MIT License](LICENSE).
