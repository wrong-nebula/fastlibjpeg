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

CFLAGS_BASE := -O3 -std=c11 -Wall -Wextra -pthread $(SYSROOT_FLAGS) -Iinclude -Isrc

ifeq ($(UNAME_S),Darwin)
    JPEG_CFLAGS := $(shell pkg-config --cflags libjpeg 2>/dev/null || echo -I/opt/homebrew/opt/jpeg-turbo/include)
    JPEG_LIBS   := $(shell pkg-config --libs libjpeg 2>/dev/null || echo -L/opt/homebrew/opt/jpeg-turbo/lib -ljpeg)
    ARCH_FLAGS  := -mcpu=native
else
    JPEG_CFLAGS := $(shell pkg-config --cflags libjpeg 2>/dev/null || true)
    JPEG_LIBS   := $(shell pkg-config --libs libjpeg 2>/dev/null || echo -ljpeg)
    ARCH_FLAGS  := -march=native
endif

LIB_OBJS := build/fjpeg_core.o build/fjpeg_huff.o

ifeq ($(UNAME_M),arm64)
    LIB_OBJS += build/fjpeg_neon.o
endif
ifeq ($(UNAME_M),aarch64)
    LIB_OBJS += build/fjpeg_neon.o
endif
ifeq ($(UNAME_M),x86_64)
    LIB_OBJS += build/fjpeg_avx2.o build/fjpeg_avx512.o
endif

.PHONY: all clean test bench

all: build/bench_jpeg build/test_exactness

build:
	mkdir -p build

build/fjpeg_core.o: src/fjpeg_core.c include/fjpeg.h src/fjpeg_internal.h | build
	$(CC) $(CFLAGS_BASE) $(ARCH_FLAGS) -c $< -o $@

build/fjpeg_huff.o: src/fjpeg_huff.c include/fjpeg.h src/fjpeg_internal.h src/fjpeg_huff_inline.h | build
	$(CC) $(CFLAGS_BASE) $(ARCH_FLAGS) -c $< -o $@

build/fjpeg_neon.o: src/fjpeg_neon.c include/fjpeg.h src/fjpeg_internal.h src/fjpeg_huff_inline.h | build
	$(CC) $(CFLAGS_BASE) $(ARCH_FLAGS) -c $< -o $@

build/fjpeg_avx2.o: src/fjpeg_avx2.c include/fjpeg.h src/fjpeg_internal.h src/fjpeg_huff_inline.h | build
	$(CC) $(CFLAGS_BASE) -mavx2 -mbmi -mbmi2 -mmovbe -mfma -c $< -o $@

build/fjpeg_avx512.o: src/fjpeg_avx512.c include/fjpeg.h src/fjpeg_internal.h src/fjpeg_huff_inline.h | build
	$(CC) $(CFLAGS_BASE) -mavx512f -mavx512bw -mavx512vl -mbmi -mbmi2 -mmovbe -mfma -c $< -o $@

build/bench_jpeg: bench/bench_jpeg.c $(LIB_OBJS) | build
	$(CC) $(CFLAGS_BASE) $(ARCH_FLAGS) $(JPEG_CFLAGS) $^ -o $@ $(JPEG_LIBS) -lm

build/test_exactness: tests/test_exactness.c $(LIB_OBJS) | build
	$(CC) $(CFLAGS_BASE) $(ARCH_FLAGS) $(JPEG_CFLAGS) $^ -o $@ $(JPEG_LIBS) -lm

test: build/test_exactness
	./build/test_exactness

bench: build/bench_jpeg
	./build/bench_jpeg

clean:
	rm -rf build
