#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>

#include <immintrin.h>
#include <sys/mman.h>

// Allocate 2 MB-aligned memory backed by transparent huge pages to minimize dTLB misses.
static float *alloc_aligned(std::size_t count) {
    constexpr std::size_t align = 2 * 1024 * 1024;
    const std::size_t bytes = ((count * sizeof(float) + align - 1) / align) * align;
    void *ptr = nullptr;
    if (posix_memalign(&ptr, align, bytes) != 0) {
        std::exit(1);
    }
    madvise(ptr, bytes, MADV_HUGEPAGE);
    return static_cast<float *>(ptr);
}

// Tuned for Intel Core Ultra 9 285K (48 KB L1d, 3 MB private L2/P-core, 36 MB L3).
// 4-loop design (jc -> pc -> ir -> jr):
// - packed_a (6 x KC = 6 KB) stays resident in 48 KB L1d.
// - packed_b (KC x NC = 2 MB) stays resident in 3 MB L2 across all rows of A.
constexpr std::size_t MR = 6;
constexpr std::size_t NR = 16;
constexpr std::size_t KC = 256;
constexpr std::size_t NC = 2048;

// +64 floats of padding allow software-pipelined loads in the last K iteration.
alignas(64) static float packed_a[MR * KC + 64];
alignas(64) static float packed_b[KC * NC + 64];

// Pack one MR-row micropanel of A[mr x kc] into contiguous 6-float K steps using SIMD 4x4 transpose.
static inline void pack_a_panel(const float *a, float *dst,
                                std::size_t mr, std::size_t kc, std::size_t lda) {
    if (mr == MR) {
        const float *r0 = a + 0 * lda;
        const float *r1 = a + 1 * lda;
        const float *r2 = a + 2 * lda;
        const float *r3 = a + 3 * lda;
        const float *r4 = a + 4 * lda;
        const float *r5 = a + 5 * lda;
        std::size_t p = 0;
        for (; p + 3 < kc; p += 4) {
            __m128 v0 = _mm_loadu_ps(r0 + p);
            __m128 v1 = _mm_loadu_ps(r1 + p);
            __m128 v2 = _mm_loadu_ps(r2 + p);
            __m128 v3 = _mm_loadu_ps(r3 + p);
            __m128 v4 = _mm_loadu_ps(r4 + p);
            __m128 v5 = _mm_loadu_ps(r5 + p);
            _MM_TRANSPOSE4_PS(v0, v1, v2, v3);
            alignas(16) float t4[4], t5[4];
            _mm_store_ps(t4, v4);
            _mm_store_ps(t5, v5);
            _mm_storeu_ps(dst + 0, v0);  dst[4]  = t4[0]; dst[5]  = t5[0];
            _mm_storeu_ps(dst + 6, v1);  dst[10] = t4[1]; dst[11] = t5[1];
            _mm_storeu_ps(dst + 12, v2); dst[16] = t4[2]; dst[17] = t5[2];
            _mm_storeu_ps(dst + 18, v3); dst[22] = t4[3]; dst[23] = t5[3];
            dst += 24;
        }
        for (; p < kc; ++p) {
            dst[0] = r0[p]; dst[1] = r1[p]; dst[2] = r2[p];
            dst[3] = r3[p]; dst[4] = r4[p]; dst[5] = r5[p];
            dst += MR;
        }
    } else {
        for (std::size_t p = 0; p < kc; ++p) {
            for (std::size_t r = 0; r < mr; ++r) dst[r] = a[r * lda + p];
            for (std::size_t r = mr; r < MR; ++r) dst[r] = 0.0f;
            dst += MR;
        }
    }
}

// Pack B[kc x nc] into contiguous NR-col micropanels (16 floats = 1 cache line per K step).
static void pack_b(const float *b, float *dst,
                   std::size_t kc, std::size_t nc, std::size_t ldb) {
    const std::size_t panel_stride = kc * NR;
    const std::size_t nc_full = (nc / NR) * NR;
    for (std::size_t p = 0; p < kc; ++p) {
        const float *src = b + p * ldb;
        float *panel = dst + p * NR;
        for (std::size_t j = 0; j < nc_full; j += NR) {
            _mm256_store_ps(panel, _mm256_loadu_ps(src + j));
            _mm256_store_ps(panel + 8, _mm256_loadu_ps(src + j + 8));
            panel += panel_stride;
        }
        if (nc_full < nc) {
            const std::size_t rem = nc - nc_full;
            for (std::size_t c = 0; c < rem; ++c) panel[c] = src[nc_full + c];
            for (std::size_t c = rem; c < NR; ++c) panel[c] = 0.0f;
        }
    }
}

#define FMA_STEP(AOFF, BOFF) \
    "vbroadcastss " #AOFF "+0(%[pa]), %%ymm2\n\t" \
    "vbroadcastss " #AOFF "+4(%[pa]), %%ymm3\n\t" \
    "vfmadd231ps %%ymm0, %%ymm2, %%ymm4\n\t" \
    "vfmadd231ps %%ymm1, %%ymm2, %%ymm5\n\t" \
    "vfmadd231ps %%ymm0, %%ymm3, %%ymm6\n\t" \
    "vfmadd231ps %%ymm1, %%ymm3, %%ymm7\n\t" \
    "vbroadcastss " #AOFF "+8(%[pa]), %%ymm2\n\t" \
    "vbroadcastss " #AOFF "+12(%[pa]), %%ymm3\n\t" \
    "vfmadd231ps %%ymm0, %%ymm2, %%ymm8\n\t" \
    "vfmadd231ps %%ymm1, %%ymm2, %%ymm9\n\t" \
    "vfmadd231ps %%ymm0, %%ymm3, %%ymm10\n\t" \
    "vfmadd231ps %%ymm1, %%ymm3, %%ymm11\n\t" \
    "vbroadcastss " #AOFF "+16(%[pa]), %%ymm2\n\t" \
    "vbroadcastss " #AOFF "+20(%[pa]), %%ymm3\n\t" \
    "vfmadd231ps %%ymm0, %%ymm2, %%ymm12\n\t" \
    "vfmadd231ps %%ymm1, %%ymm2, %%ymm13\n\t" \
    "vfmadd231ps %%ymm0, %%ymm3, %%ymm14\n\t" \
    "vfmadd231ps %%ymm1, %%ymm3, %%ymm15\n\t" \
    "vmovaps " #BOFF "(%[pb]), %%ymm0\n\t" \
    "vmovaps " #BOFF "+32(%[pb]), %%ymm1\n\t"

#define KERNEL_BODY \
    "vmovaps (%[pb]), %%ymm0\n\t" \
    "vmovaps 32(%[pb]), %%ymm1\n\t" \
    "lea (%[ldc], %[ldc], 2), %%rax\n\t" \
    "lea (%[c], %%rax, 1), %%rdx\n\t" \
    "prefetcht0 (%[c])\n\t" \
    "prefetcht0 (%[c], %[ldc], 1)\n\t" \
    "prefetcht0 (%[c], %[ldc], 2)\n\t" \
    "prefetcht0 (%%rdx)\n\t" \
    "prefetcht0 (%%rdx, %[ldc], 1)\n\t" \
    "prefetcht0 (%%rdx, %[ldc], 2)\n\t" \
    "vxorps %%ymm4, %%ymm4, %%ymm4\n\t" \
    "vxorps %%ymm5, %%ymm5, %%ymm5\n\t" \
    "vxorps %%ymm6, %%ymm6, %%ymm6\n\t" \
    "vxorps %%ymm7, %%ymm7, %%ymm7\n\t" \
    "vxorps %%ymm8, %%ymm8, %%ymm8\n\t" \
    "vxorps %%ymm9, %%ymm9, %%ymm9\n\t" \
    "vxorps %%ymm10, %%ymm10, %%ymm10\n\t" \
    "vxorps %%ymm11, %%ymm11, %%ymm11\n\t" \
    "vxorps %%ymm12, %%ymm12, %%ymm12\n\t" \
    "vxorps %%ymm13, %%ymm13, %%ymm13\n\t" \
    "vxorps %%ymm14, %%ymm14, %%ymm14\n\t" \
    "vxorps %%ymm15, %%ymm15, %%ymm15\n\t" \
    "test %[ki], %[ki]\n\t" \
    "jz 2f\n\t" \
    ".p2align 4\n\t" \
    "1:\n\t" \
    FMA_STEP(0, 64) \
    FMA_STEP(24, 128) \
    FMA_STEP(48, 192) \
    FMA_STEP(72, 256) \
    "add $96, %[pa]\n\t" \
    "add $256, %[pb]\n\t" \
    "dec %[ki]\n\t" \
    "jne 1b\n\t" \
    "2:\n\t" \
    "test %[kl], %[kl]\n\t" \
    "jz 4f\n\t" \
    "3:\n\t" \
    FMA_STEP(0, 64) \
    "add $24, %[pa]\n\t" \
    "add $64, %[pb]\n\t" \
    "dec %[kl]\n\t" \
    "jne 3b\n\t" \
    "4:\n\t"

// 6x16 AVX2+FMA microkernel: prefetches C before K loop and accumulates after K loop
// so the FMA pipeline never stalls waiting on L3/DRAM loads of C.
template <bool FirstK>
static inline void microkernel_6x16(const float *pa, const float *pb,
                                    float *c, std::size_t kc, std::size_t ldc_bytes) {
    std::size_t k_iter = kc / 4;
    std::size_t k_left = kc % 4;
    if constexpr (FirstK) {
        __asm__ __volatile__(
            KERNEL_BODY
            "vmovups %%ymm4, (%[c])\n\t"
            "vmovups %%ymm5, 32(%[c])\n\t"
            "vmovups %%ymm6, (%[c], %[ldc], 1)\n\t"
            "vmovups %%ymm7, 32(%[c], %[ldc], 1)\n\t"
            "vmovups %%ymm8, (%[c], %[ldc], 2)\n\t"
            "vmovups %%ymm9, 32(%[c], %[ldc], 2)\n\t"
            "vmovups %%ymm10, (%%rdx)\n\t"
            "vmovups %%ymm11, 32(%%rdx)\n\t"
            "vmovups %%ymm12, (%%rdx, %[ldc], 1)\n\t"
            "vmovups %%ymm13, 32(%%rdx, %[ldc], 1)\n\t"
            "vmovups %%ymm14, (%%rdx, %[ldc], 2)\n\t"
            "vmovups %%ymm15, 32(%%rdx, %[ldc], 2)\n\t"
            : [pa] "+r"(pa), [pb] "+r"(pb), [ki] "+r"(k_iter), [kl] "+r"(k_left)
            : [c] "r"(c), [ldc] "r"(ldc_bytes)
            : "rax", "rdx", "cc", "memory",
              "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
              "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15"
        );
    } else {
        __asm__ __volatile__(
            KERNEL_BODY
            "vaddps (%[c]), %%ymm4, %%ymm4\n\t"
            "vaddps 32(%[c]), %%ymm5, %%ymm5\n\t"
            "vmovups %%ymm4, (%[c])\n\t"
            "vmovups %%ymm5, 32(%[c])\n\t"
            "vaddps (%[c], %[ldc], 1), %%ymm6, %%ymm6\n\t"
            "vaddps 32(%[c], %[ldc], 1), %%ymm7, %%ymm7\n\t"
            "vmovups %%ymm6, (%[c], %[ldc], 1)\n\t"
            "vmovups %%ymm7, 32(%[c], %[ldc], 1)\n\t"
            "vaddps (%[c], %[ldc], 2), %%ymm8, %%ymm8\n\t"
            "vaddps 32(%[c], %[ldc], 2), %%ymm9, %%ymm9\n\t"
            "vmovups %%ymm8, (%[c], %[ldc], 2)\n\t"
            "vmovups %%ymm9, 32(%[c], %[ldc], 2)\n\t"
            "vaddps (%%rdx), %%ymm10, %%ymm10\n\t"
            "vaddps 32(%%rdx), %%ymm11, %%ymm11\n\t"
            "vmovups %%ymm10, (%%rdx)\n\t"
            "vmovups %%ymm11, 32(%%rdx)\n\t"
            "vaddps (%%rdx, %[ldc], 1), %%ymm12, %%ymm12\n\t"
            "vaddps 32(%%rdx, %[ldc], 1), %%ymm13, %%ymm13\n\t"
            "vmovups %%ymm12, (%%rdx, %[ldc], 1)\n\t"
            "vmovups %%ymm13, 32(%%rdx, %[ldc], 1)\n\t"
            "vaddps (%%rdx, %[ldc], 2), %%ymm14, %%ymm14\n\t"
            "vaddps 32(%%rdx, %[ldc], 2), %%ymm15, %%ymm15\n\t"
            "vmovups %%ymm14, (%%rdx, %[ldc], 2)\n\t"
            "vmovups %%ymm15, 32(%%rdx, %[ldc], 2)\n\t"
            : [pa] "+r"(pa), [pb] "+r"(pb), [ki] "+r"(k_iter), [kl] "+r"(k_left)
            : [c] "r"(c), [ldc] "r"(ldc_bytes)
            : "rax", "rdx", "cc", "memory",
              "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
              "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15"
        );
    }
}

void matmul(const float *a, const float *b, float *c, std::size_t n) {
    alignas(64) float edge_c[MR * NR];
    const std::size_t ldc_bytes = n * sizeof(float);

    for (std::size_t jc = 0; jc < n; jc += NC) {
        const std::size_t nc = std::min(NC, n - jc);

        for (std::size_t pc = 0; pc < n; pc += KC) {
            const std::size_t kc = std::min(KC, n - pc);
            const bool first_k = (pc == 0);
            pack_b(&b[pc * n + jc], packed_b, kc, nc, n);

            for (std::size_t ir = 0; ir < n; ir += MR) {
                const std::size_t mr = std::min(MR, n - ir);
                pack_a_panel(&a[ir * n + pc], packed_a, mr, kc, n);

                for (std::size_t jr = 0; jr < nc; jr += NR) {
                    const std::size_t nr = std::min(NR, nc - jr);
                    float *cp = &c[ir * n + jc + jr];

                    if (mr == MR && nr == NR) {
                        if (first_k) {
                            microkernel_6x16<true>(packed_a, &packed_b[jr * kc], cp, kc, ldc_bytes);
                        } else {
                            microkernel_6x16<false>(packed_a, &packed_b[jr * kc], cp, kc, ldc_bytes);
                        }
                    } else {
                        if (!first_k) {
                            for (std::size_t r = 0; r < mr; ++r)
                                std::copy_n(cp + r * n, nr, edge_c + r * NR);
                        }
                        if (first_k) {
                            microkernel_6x16<true>(packed_a, &packed_b[jr * kc], edge_c, kc, NR * sizeof(float));
                        } else {
                            microkernel_6x16<false>(packed_a, &packed_b[jr * kc], edge_c, kc, NR * sizeof(float));
                        }
                        for (std::size_t r = 0; r < mr; ++r)
                            std::copy_n(edge_c + r * NR, nr, cp + r * n);
                    }
                }
            }
        }
    }
}

int main() {
    constexpr int REPEATS = 5;
    std::cout << "c++ isa=AVX2+FMA dtype=float32 threads=1 avx512=no repeats=" << REPEATS << '\n';

    for (const std::size_t n : {1024, 2048, 4096, 8192}) {
        float *a = alloc_aligned(n * n);
        float *b = alloc_aligned(n * n);
        float *c = alloc_aligned(n * n);

        std::mt19937 rng(12345);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (std::size_t i = 0; i < n * n; ++i) a[i] = dist(rng);
        for (std::size_t i = 0; i < n * n; ++i) b[i] = dist(rng);

        matmul(a, b, c, n);  // warm up caches and branch predictors

        std::array<double, REPEATS> seconds{};
        for (double &sample : seconds) {
            const auto start = std::chrono::steady_clock::now();
            matmul(a, b, c, n);
            const auto end = std::chrono::steady_clock::now();
            sample = std::chrono::duration<double>(end - start).count();
        }
        std::sort(seconds.begin(), seconds.end());
        const double median = seconds[REPEATS / 2];
        const double gflops = (2.0 * n * n * n) / median / 1e9;

        std::cout << "N=" << std::left << std::setw(5) << n << std::right
                  << " median_seconds=" << std::fixed << std::setprecision(6) << median
                  << " median_gflops=" << std::setprecision(2) << gflops << '\n';

        std::free(a);
        std::free(b);
        std::free(c);
    }
    return 0;
}
