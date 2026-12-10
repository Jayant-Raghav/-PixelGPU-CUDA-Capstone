import argparse
import csv
from pathlib import Path

from src.image_utils import list_images, load_image, save_image, ensure_dir
from src import cpu_filters, gpu_filters
from src.benchmark import time_cpu, time_gpu


CPU_FILTERS = {
    "grayscale": cpu_filters.grayscale,
    "brightness": cpu_filters.brightness,
    "contrast": cpu_filters.contrast,
    "blur": cpu_filters.gaussian_blur,
    "sobel": cpu_filters.sobel_edge,
}

GPU_FILTERS = {
    "grayscale": gpu_filters.grayscale,
    "brightness": gpu_filters.brightness,
    "contrast": gpu_filters.contrast,
    "blur": gpu_filters.gaussian_blur,
    "sobel": gpu_filters.sobel_edge,
}


def parse_args():
    parser = argparse.ArgumentParser(description="PixelGPU Capstone Project")
    parser.add_argument("--input_dir", default="data/input", help="Directory containing input images")
    parser.add_argument("--output_dir", default="results/images", help="Directory for output images")
    parser.add_argument("--filter", default="grayscale",
                        choices=["grayscale", "brightness", "contrast", "blur", "sobel"],
                        help="Filter to apply")
    parser.add_argument("--mode", default="both", choices=["cpu", "gpu", "both"], help="Execution mode")
    parser.add_argument("--brightness_value", type=int, default=30, help="Brightness increment")
    parser.add_argument("--contrast_factor", type=float, default=1.2, help="Contrast factor")
    parser.add_argument("--sigma", type=float, default=1.0, help="Gaussian blur sigma")
    parser.add_argument("--benchmark_file", default="results/benchmark.csv", help="CSV benchmark output")
    return parser.parse_args()


def run_filter(filter_name, mode, image, args):
    cpu_func = CPU_FILTERS[filter_name]
    gpu_func = GPU_FILTERS[filter_name]

    cpu_output = None
    gpu_output = None
    cpu_time = None
    gpu_time = None

    if filter_name == "brightness":
        cpu_params = {"value": args.brightness_value}
        gpu_params = {"value": args.brightness_value}
    elif filter_name == "contrast":
        cpu_params = {"factor": args.contrast_factor}
        gpu_params = {"factor": args.contrast_factor}
    elif filter_name == "blur":
        cpu_params = {"sigma": args.sigma}
        gpu_params = {"sigma": args.sigma}
    else:
        cpu_params = {}
        gpu_params = {}

    if mode in ("cpu", "both"):
        cpu_output, cpu_time = time_cpu(cpu_func, image, **cpu_params)

    if mode in ("gpu", "both"):
        gpu_output, gpu_time = time_gpu(gpu_func, image, **gpu_params)

    return cpu_output, cpu_time, gpu_output, gpu_time


def main():
    args = parse_args()

    ensure_dir(args.output_dir)
    ensure_dir("results")
    ensure_dir("results/logs")

    image_paths = list_images(args.input_dir)

    if not image_paths:
        print(f"No images found in {args.input_dir}")
        return

    rows = []

    print("=" * 70)
    print("PixelGPU Capstone Project")
    print("=" * 70)
    print(f"Filter: {args.filter}")
    print(f"Mode: {args.mode}")
    print(f"Images found: {len(image_paths)}")
    print("=" * 70)

    for image_path in image_paths:
        print(f"Processing: {image_path.name}")
        image = load_image(str(image_path))

        cpu_output, cpu_time, gpu_output, gpu_time = run_filter(args.filter, args.mode, image, args)

        stem = image_path.stem

        if cpu_output is not None:
            cpu_out_path = Path(args.output_dir) / f"{stem}_{args.filter}_cpu.png"
            save_image(cpu_output, str(cpu_out_path))
        else:
            cpu_out_path = ""

        if gpu_output is not None:
            gpu_out_path = Path(args.output_dir) / f"{stem}_{args.filter}_gpu.png"
            save_image(gpu_output, str(gpu_out_path))
        else:
            gpu_out_path = ""

        speedup = ""
        if cpu_time is not None and gpu_time is not None and gpu_time > 0:
            speedup = cpu_time / gpu_time

        rows.append({
            "image_name": image_path.name,
            "filter": args.filter,
            "mode": args.mode,
            "cpu_time_ms": "" if cpu_time is None else round(cpu_time, 4),
            "gpu_time_ms": "" if gpu_time is None else round(gpu_time, 4),
            "speedup": "" if speedup == "" else round(speedup, 4),
            "cpu_output": str(cpu_out_path),
            "gpu_output": str(gpu_out_path),
        })

        if cpu_time is not None:
            print(f"  CPU time: {cpu_time:.4f} ms")
        if gpu_time is not None:
            print(f"  GPU time: {gpu_time:.4f} ms")
        if speedup != "":
            print(f"  Speedup: {speedup:.2f}x")

    with open(args.benchmark_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "image_name", "filter", "mode", "cpu_time_ms", "gpu_time_ms",
            "speedup", "cpu_output", "gpu_output"
        ])
        writer.writeheader()
        writer.writerows(rows)

    print("=" * 70)
    print(f"Benchmark saved to: {args.benchmark_file}")
    print(f"Output images saved to: {args.output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()