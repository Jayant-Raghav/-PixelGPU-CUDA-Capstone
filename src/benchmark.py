
import time
from statistics import median

import cupy as cp


def time_cpu(func, *args, **kwargs):
    timings = []

    for _ in range(3):
        start = time.perf_counter()
        output = func(*args, **kwargs)
        timings.append((time.perf_counter() - start) * 1000)

    return output, median(timings)


def time_gpu(func, *args, **kwargs):
    # Warm-up to exclude first-time compilation overhead.
    func(*args, **kwargs)
    cp.cuda.Stream.null.synchronize()

    timings = []

    for _ in range(3):
        cp.cuda.Stream.null.synchronize()
        start = time.perf_counter()

        output = func(*args, **kwargs)
        cp.cuda.Stream.null.synchronize()

        timings.append((time.perf_counter() - start) * 1000)

    return output, median(timings)
