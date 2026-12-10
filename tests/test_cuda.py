
import cupy as cp
import numpy as np

square_kernel = cp.RawKernel(r'''
extern "C" __global__
void square(const float* input, float* output, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        output[i] = input[i] * input[i];
    }
}
''', 'square')


def main():
    n = 1024 * 1024

    input_data = cp.arange(n, dtype=cp.float32)
    output_data = cp.empty_like(input_data)

    threads = 256
    blocks = (n + threads - 1) // threads

    start = cp.cuda.Event()
    end = cp.cuda.Event()

    # Warm-up and kernel compilation
    square_kernel(
        (blocks,), (threads,),
        (input_data, output_data, np.int32(n))
    )
    cp.cuda.Stream.null.synchronize()

    start.record()

    square_kernel(
        (blocks,), (threads,),
        (input_data, output_data, np.int32(n))
    )

    end.record()
    end.synchronize()

    elapsed = cp.cuda.get_elapsed_time(start, end)
    valid = bool(cp.allclose(output_data, input_data ** 2))

    device = cp.cuda.runtime.getDeviceProperties(0)

    print("=" * 50)
    print("PixelGPU - CUDA Kernel Test")
    print("=" * 50)
    print("GPU:", device["name"].decode())
    print("Elements processed:", n)
    print("Threads per block:", threads)
    print("Total blocks:", blocks)
    print(f"Execution time: {elapsed:.4f} ms")
    print("Output:", cp.asnumpy(output_data[:10]))
    print("Validation:", "PASSED" if valid else "FAILED")
    print("=" * 50)

    if not valid:
        raise RuntimeError("CUDA validation failed")


if __name__ == "__main__":
    main()
