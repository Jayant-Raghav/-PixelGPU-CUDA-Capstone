import cupy as cp
import numpy as np
from cupyx.scipy import ndimage as cndimage


grayscale_kernel = cp.RawKernel(r'''
extern "C" __global__
void grayscale_kernel(const unsigned char* input, unsigned char* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = (y * width + x) * 3;
        unsigned char r = input[idx];
        unsigned char g = input[idx + 1];
        unsigned char b = input[idx + 2];

        float gray = 0.299f * r + 0.587f * g + 0.114f * b;
        output[y * width + x] = (unsigned char)gray;
    }
}
''', 'grayscale_kernel')


brightness_kernel = cp.RawKernel(r'''
extern "C" __global__
void brightness_kernel(const unsigned char* input, unsigned char* output, int total, int value) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < total) {
        int temp = input[i] + value;
        if (temp > 255) temp = 255;
        if (temp < 0) temp = 0;
        output[i] = (unsigned char)temp;
    }
}
''', 'brightness_kernel')


contrast_kernel = cp.RawKernel(r'''
extern "C" __global__
void contrast_kernel(const unsigned char* input, unsigned char* output, int total, float factor) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < total) {
        float temp = ((float)input[i] - 128.0f) * factor + 128.0f;
        if (temp > 255.0f) temp = 255.0f;
        if (temp < 0.0f) temp = 0.0f;
        output[i] = (unsigned char)temp;
    }
}
''', 'contrast_kernel')


def grayscale(image: np.ndarray, block_size=(16, 16)) -> np.ndarray:
    gpu_input = cp.asarray(image, dtype=cp.uint8)
    height, width, _ = gpu_input.shape
    gpu_output = cp.empty((height, width), dtype=cp.uint8)

    block = block_size
    grid = (
        (width + block[0] - 1) // block[0],
        (height + block[1] - 1) // block[1]
    )

    grayscale_kernel(grid, block, (gpu_input, gpu_output, np.int32(width), np.int32(height)))
    cp.cuda.Stream.null.synchronize()
    return cp.asnumpy(gpu_output)


def brightness(image: np.ndarray, value: int = 30, threads: int = 256) -> np.ndarray:
    gpu_input = cp.asarray(image, dtype=cp.uint8)
    gpu_output = cp.empty_like(gpu_input)

    total = gpu_input.size
    blocks = (total + threads - 1) // threads

    brightness_kernel((blocks,), (threads,), (gpu_input, gpu_output, np.int32(total), np.int32(value)))
    cp.cuda.Stream.null.synchronize()
    return cp.asnumpy(gpu_output)


def contrast(image: np.ndarray, factor: float = 1.2, threads: int = 256) -> np.ndarray:
    gpu_input = cp.asarray(image, dtype=cp.uint8)
    gpu_output = cp.empty_like(gpu_input)

    total = gpu_input.size
    blocks = (total + threads - 1) // threads

    contrast_kernel((blocks,), (threads,), (gpu_input, gpu_output, np.int32(total), np.float32(factor)))
    cp.cuda.Stream.null.synchronize()
    return cp.asnumpy(gpu_output)


def gaussian_blur(image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    gpu_input = cp.asarray(image, dtype=cp.float32)

    if gpu_input.ndim == 3:
        channels = [cndimage.gaussian_filter(gpu_input[:, :, c], sigma=sigma) for c in range(3)]
        gpu_output = cp.stack(channels, axis=2)
    else:
        gpu_output = cndimage.gaussian_filter(gpu_input, sigma=sigma)

    cp.cuda.Stream.null.synchronize()
    return cp.asnumpy(cp.clip(gpu_output, 0, 255).astype(cp.uint8))



def sobel_edge(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        rgb = cp.asarray(image, dtype=cp.int32)

        gpu_input = (
            299 * rgb[:, :, 0]
            + 587 * rgb[:, :, 1]
            + 114 * rgb[:, :, 2]
        ) // 1000

        gpu_input = gpu_input.astype(cp.float32)
    else:
        gpu_input = cp.asarray(image, dtype=cp.float32)

    dx = cndimage.sobel(
        gpu_input, axis=1, mode="reflect"
    )

    dy = cndimage.sobel(
        gpu_input, axis=0, mode="reflect"
    )

    mag = cp.sqrt(dx ** 2 + dy ** 2)
    maximum = cp.max(mag)

    mag = (mag / cp.maximum(maximum, 1e-8)) * 255.0

    gpu_output = cp.clip(mag, 0, 255).astype(cp.uint8)

    cp.cuda.Stream.null.synchronize()

    return cp.asnumpy(gpu_output)
