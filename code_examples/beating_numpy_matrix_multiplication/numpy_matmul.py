import os
import time

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

REPEATS = 5

rng = np.random.default_rng(12345)
print(f"numpy={np.__version__} dtype=float32 threads=1 repeats={REPEATS}")
for n in (1024, 2048, 4096, 8192):
    a = rng.standard_normal((n, n), dtype=np.float32)
    b = rng.standard_normal((n, n), dtype=np.float32)
    _ = a @ b  # warm up BLAS
    samples = []
    for repeat in range(REPEATS):
        start = time.perf_counter()
        c = a @ b
        samples.append(time.perf_counter() - start)
    samples.sort()
    median = samples[REPEATS // 2]
    print(f"N={n:<5} median_seconds={median:.6f} median_gflops={2 * n**3 / median / 1e9:.2f}")
