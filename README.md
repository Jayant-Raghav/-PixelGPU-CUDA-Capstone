# PixelGPU Capstone

## GPU-Accelerated Batch Image Processing and Benchmarking using CuPy

PixelGPU is a GPU computing capstone project that demonstrates how CUDA-enabled parallel processing can accelerate common image processing tasks. The project implements CPU and GPU versions of multiple image filters and compares their execution performance across several images.

## Features

- Grayscale conversion
- Brightness adjustment
- Contrast enhancement
- Gaussian blur
- Sobel edge detection
- CPU vs GPU benchmarking
- Batch image processing
- Output image validation
- CSV benchmark reporting
- Performance visualization

## Technologies Used

- Python
- CuPy
- NumPy
- SciPy
- Pillow
- Matplotlib
- Pandas
- NVIDIA GeForce RTX 4050 Laptop GPU

## Project Structure

```text
PixelGPU-Capstone/
├── data/
│   └── input/
├── docs/
├── results/
│   ├── images/
│   ├── logs/
│   ├── benchmark_grayscale.csv
│   ├── benchmark_brightness.csv
│   ├── benchmark_contrast.csv
│   ├── benchmark_blur.csv
│   ├── benchmark_sobel.csv
│   ├── benchmark_summary.csv
│   ├── validation.csv
│   ├── performance_comparison.png
│   └── speedup_summary.png
├── scripts/
│   ├── plot_results.py
│   └── validate_results.py
├── src/
│   ├── __init__.py
│   ├── benchmark.py
│   ├── cpu_filters.py
│   ├── gpu_filters.py
│   └── image_utils.py
├── tests/
│   └── test_cuda.py
├── main.py
├── requirements.txt
└── run.ps1

## Key Results

All experiments were performed locally on an NVIDIA GeForce RTX 4050 Laptop GPU with 6 GB of GPU memory using Python 3.13 and CuPy 14.2.0.

| Filter | Average CPU Time (ms) | Average GPU Time (ms) | Average Speedup |
|---|---:|---:|---:|
| Grayscale | 83.30 | 4.16 | 19.61x |
| Brightness | 34.68 | 6.52 | 5.05x |
| Contrast | 222.44 | 17.95 | 12.45x |
| Gaussian Blur | 281.97 | 27.01 | 9.49x |
| Sobel Edge Detection | 338.23 | 35.88 | 8.98x |

- Overall average speedup: 11.12x
- Maximum individual speedup: 22.62x
- Number of test images: 5
- Number of filters: 5
- CPU/GPU output comparisons: 25
- Validation pass rate: 100% under the specified numerical tolerance
- GPU outperformed the CPU in all 25 benchmark cases.

## Benchmark Methodology

Each GPU operation was warmed up before measurement to exclude first-time initialization and kernel compilation overhead. CPU and GPU execution times were measured three times using wall-clock timing, with the median reported for each image.

GPU timings include host-to-device and device-to-host memory transfers. Image loading and output file saving are excluded from both CPU and GPU measurements.

Average speedup is calculated as the arithmetic mean of individual CPU-to-GPU execution time ratios.

## Performance Graphs

![CPU vs GPU Performance](results/performance_comparison.png)

![GPU Speedup](results/speedup_summary.png)

## Correctness Validation

All 25 CPU and GPU output pairs passed validation using a maximum permitted pixel intensity difference of 2.

The complete validation report is available in `results/validation.csv`.