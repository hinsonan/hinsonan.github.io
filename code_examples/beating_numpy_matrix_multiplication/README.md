# NumPy Matrix Multiplication Benchmark

Runs float32 matrix multiplication with a single BLAS thread over powers of two from 1024 to 8192, printing seconds and GFLOPS for each size:

```bash
python numpy_matmul.py
```

## Explainer video

`matmul_explained.mp4` (101 s, 1920x1080, 30 fps) walks through the implementation with the real source of `matmul.cpp` shown beside the animation:

1. the CPU and its cache hierarchy
2. the naive triple loop and why it stalls
3. the 4-loop blocking scheme (`jc -> pc -> ir -> jr`)
4. packing `A` and `B` for L1d/L2
5. the 6x16 AVX2+FMA microkernel and its 16 YMM registers
6. deferring the `C` load until after the K loop
7. the measured GFLOPS against NumPy

Regenerate it (needs Pillow and ffmpeg):

```bash
python make_video.py
python make_video.py --still 42.5 frame.png   # render one frame
```

## C++ benchmark

Intel reports 36 MB of Intel Smart Cache (L3) and 40 MB total L2 cache for the Core Ultra 9 285K:

- https://www.intel.com/content/www/us/en/products/sku/241060/intel-core-ultra-9-processor-285k-36m-cache-up-to-5-70-ghz/specifications.html

The custom C++ implementation uses no BLAS library. It uses float32, AVX2+FMA, 2 MB huge-page-aligned buffers, SIMD 4×4 transpose packing for `A`, and a reduced 4-loop design (`jc -> pc -> ir -> jr`) tuned to the 285K cache hierarchy:

- `packed_a` (`6 × KC = 6 KB`) stays resident in the 48 KB L1d cache.
- `packed_b` (`KC × NC = 2 MB`) stays resident in the 3 MB private L2 cache per P-core.
- A software-pipelined 6×16 AVX2+FMA microkernel uses 12 accumulator YMM registers, 2 B vectors, and 2 alternating A broadcasts (16 YMM registers total, zero register spills) with 4× K-unrolling.
- `C` is prefetched before the K loop and accumulated *after* the K loop (`vaddps` + `vmovups`), so the FMA pipeline never stalls waiting on L3/DRAM loads of `C`.

This CPU does not expose AVX512 floating-point instructions; `lscpu` and `-march=native` report AVX2 and FMA only.

```bash
g++ -O3 -march=native -mavx2 -mfma -std=c++20 -o matmul matmul.cpp
./matmul
```

It runs `N = 1024, 2048, 4096, 8192` in one pass, one warm-up then 5 timed runs per size, and prints the median seconds and GFLOPS.

Verified float32 single-thread results on the Core Ultra 9 285K (median of 5; verified against a naive triple-loop reference on `N = 64, 128, 137, 300`, `max_abs_err <= 1.14e-5`):

| N | NumPy/OpenBLAS | Custom C++ (4-loop AVX2+FMA) | Speedup |
|---:|---:|---:|---:|
| 1024 | 151.82 GFLOPS | **157.18 GFLOPS** | +3.5% |
| 2048 | 157.63 GFLOPS | **160.05 GFLOPS** | +1.5% |
| 4096 | 159.21 GFLOPS | **160.69 GFLOPS** | +0.9% |
| 8192 | 161.07 GFLOPS | **161.72 GFLOPS** | +0.4% |

For comparable results:

- Use the same NumPy build and data type.
- Both programs run one warm-up pass, then 5 timed passes per size, and report the median.
- Run on an otherwise idle machine.

GFLOPS is calculated as `2 × N³ / elapsed_seconds / 1e9`.
