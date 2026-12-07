UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

ifeq ($(UNAME_S),Darwin)
    ifneq ($(wildcard /Library/Developer/CommandLineTools/usr/bin/clang),)
        CC := /Library/Developer/CommandLineTools/usr/bin/clang
        SYSROOT_FLAGS := -isysroot /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk
    else
        CC ?= clang
        SYSROOT_FLAGS :=
    endif
else
    CC ?= gcc
    SYSROOT_FLAGS :=
endif

CFLAGS_BASE := -O3 -std=c11 -Wall -Wextra -pthread $(SYSROOT_FLAGS) -Iinclude -Isrc $(EXTRA_CFLAGS)

ifeq ($(UNAME_S),Darwin)
    JPEG_CFLAGS ?= $(shell pkg-config --cflags libjpeg 2>/dev/null || echo -I/opt/homebrew/opt/jpeg-turbo/include)
    JPEG_LIBS   ?= $(shell pkg-config --libs libjpeg 2>/dev/null || echo -L/opt/homebrew/opt/jpeg-turbo/lib -ljpeg)
    ARCH_FLAGS  := -mcpu=native
else
    ifdef TURBO_PREFIX
        JPEG_CFLAGS := -I$(TURBO_PREFIX)/include
        JPEG_LIBS   := $(TURBO_PREFIX)/lib/libjpeg.a
    else
        JPEG_CFLAGS ?= $(shell pkg-config --cflags libjpeg 2>/dev/null || true)
        JPEG_LIBS   ?= $(shell pkg-config --libs libjpeg 2>/dev/null || echo -ljpeg)
    endif
    ARCH_FLAGS  := -march=native
endif

LIB_OBJS := build/fjpeg_core.o build/fjpeg_huff.o

ifeq ($(UNAME_M),arm64)
    LIB_OBJS += build/fjpeg_neon.o build/fjpeg_huff_arm64.o
endif
ifeq ($(UNAME_M),aarch64)
    LIB_OBJS += build/fjpeg_neon.o build/fjpeg_huff_arm64.o
endif
ifeq ($(UNAME_M),x86_64)
    LIB_OBJS += build/fjpeg_avx2.o build/fjpeg_avx512.o build/fjpeg_huff_x64.o
endif

.PHONY: all clean test bench pgo

all: build/bench_jpeg build/test_exactness

build:
	mkdir -p build

build/fjpeg_core.o: src/fjpeg_core.c include/fjpeg.h src/fjpeg_internal.h | build
	$(CC) $(CFLAGS_BASE) $(ARCH_FLAGS) -c $< -o $@

build/fjpeg_huff.o: src/fjpeg_huff.c include/fjpeg.h src/fjpeg_internal.h src/fjpeg_huff_inline.h | build
	$(CC) $(CFLAGS_BASE) $(ARCH_FLAGS) -c $< -o $@

build/fjpeg_neon.o: src/fjpeg_neon.c include/fjpeg.h src/fjpeg_internal.h src/fjpeg_huff_inline.h | build
	$(CC) $(CFLAGS_BASE) $(ARCH_FLAGS) -c $< -o $@

build/fjpeg_huff_arm64.o: src/fjpeg_huff_arm64.S | build
	$(CC) $(EXTRA_ASFLAGS) -c $< -o $@

build/fjpeg_avx2.o: src/fjpeg_avx2.c include/fjpeg.h src/fjpeg_internal.h src/fjpeg_huff_inline.h | build
	$(CC) $(CFLAGS_BASE) -mavx2 -mbmi -mbmi2 -mmovbe -mfma -c $< -o $@

build/fjpeg_avx512.o: src/fjpeg_avx512.c include/fjpeg.h src/fjpeg_internal.h src/fjpeg_huff_inline.h | build
	$(CC) $(CFLAGS_BASE) -mavx512f -mavx512bw -mavx512vl -mbmi -mbmi2 -mmovbe -mfma -c $< -o $@

build/fjpeg_huff_x64.o: src/fjpeg_huff_x64.S | build
	$(CC) $(EXTRA_ASFLAGS) -c $< -o $@

build/bench_jpeg: bench/bench_jpeg.c $(LIB_OBJS) | build
	$(CC) $(CFLAGS_BASE) $(ARCH_FLAGS) $(JPEG_CFLAGS) $^ -o $@ $(JPEG_LIBS) -lm

build/test_exactness: tests/test_exactness.c $(LIB_OBJS) | build
	$(CC) $(CFLAGS_BASE) $(ARCH_FLAGS) $(JPEG_CFLAGS) $^ -o $@ $(JPEG_LIBS) -lm

test: build/test_exactness
	./build/test_exactness

bench: build/bench_jpeg
	./build/bench_jpeg

# Profile-Guided Optimization + LTO build (supports both GCC and Clang)
PGO_DIR := .pgo_data
pgo:
	rm -rf $(PGO_DIR) build
	mkdir -p $(PGO_DIR)
	@if $(CC) --version 2>&1 | grep -qi clang; then \
		PROFDATA=$$(command -v llvm-profdata 2>/dev/null || command -v llvm-profdata-18 2>/dev/null || ls /Library/Developer/CommandLineTools/usr/bin/llvm-profdata 2>/dev/null || true); \
		if [ -z "$$PROFDATA" ]; then echo "Error: llvm-profdata not found"; exit 1; fi; \
		$(MAKE) CC="$(CC)" EXTRA_CFLAGS="-fprofile-instr-generate=$(PGO_DIR)/fjpeg.profraw -flto" build/bench_jpeg && \
		./build/bench_jpeg --iters 5 --warmup 2 >/dev/null && \
		"$$PROFDATA" merge -o $(PGO_DIR)/fjpeg.profdata $(PGO_DIR)/fjpeg.profraw && \
		rm -rf build && $(MAKE) CC="$(CC)" EXTRA_CFLAGS="-fprofile-instr-use=$(PGO_DIR)/fjpeg.profdata -Wno-profile-instr-unprofiled -flto" all; \
	else \
		$(MAKE) CC="$(CC)" EXTRA_CFLAGS="-fprofile-generate=$(PGO_DIR) -flto" build/bench_jpeg && \
		./build/bench_jpeg --iters 5 --warmup 2 >/dev/null && \
		rm -rf build && $(MAKE) CC="$(CC)" EXTRA_CFLAGS="-fprofile-use=$(PGO_DIR) -fprofile-correction -Wno-missing-profile -flto" all; \
	fi
	rm -rf $(PGO_DIR)

clean:
	rm -rf build $(PGO_DIR)
