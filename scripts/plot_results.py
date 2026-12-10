from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


BENCHMARK_FILES = [
    "results/benchmark_grayscale.csv",
    "results/benchmark_brightness.csv",
    "results/benchmark_contrast.csv",
    "results/benchmark_blur.csv",
    "results/benchmark_sobel.csv",
]


def main():
    frames = []

    for file in BENCHMARK_FILES:
        path = Path(file)
        if path.exists():
            df = pd.read_csv(path)
            frames.append(df)

    if not frames:
        raise RuntimeError("No benchmark CSV files found.")

    df = pd.concat(frames, ignore_index=True)

    df["cpu_time_ms"] = pd.to_numeric(df["cpu_time_ms"], errors="coerce")
    df["gpu_time_ms"] = pd.to_numeric(df["gpu_time_ms"], errors="coerce")
    df["speedup"] = pd.to_numeric(df["speedup"], errors="coerce")

    summary = (
        df.groupby("filter", as_index=False)[["cpu_time_ms", "gpu_time_ms", "speedup"]]
        .mean()
        .sort_values("filter")
    )

    Path("results").mkdir(exist_ok=True)
    summary.to_csv("results/benchmark_summary.csv", index=False)

    # Chart 1: average CPU vs GPU time per filter
    plt.figure(figsize=(10, 6))
    x = range(len(summary))
    width = 0.35

    plt.bar([i - width / 2 for i in x], summary["cpu_time_ms"], width=width, label="CPU")
    plt.bar([i + width / 2 for i in x], summary["gpu_time_ms"], width=width, label="GPU")

    plt.xticks(list(x), summary["filter"])
    plt.ylabel("Average Time (ms)")
    plt.xlabel("Filter")
    plt.title("Average CPU vs GPU Execution Time by Filter")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/performance_comparison.png", dpi=300)
    plt.close()

    # Chart 2: average speedup per filter
    plt.figure(figsize=(10, 6))
    plt.bar(summary["filter"], summary["speedup"])
    plt.ylabel("Average Speedup (CPU Time / GPU Time)")
    plt.xlabel("Filter")
    plt.title("Average GPU Speedup by Filter")
    plt.tight_layout()
    plt.savefig("results/speedup_summary.png", dpi=300)
    plt.close()

    print("Saved:")
    print(" - results/benchmark_summary.csv")
    print(" - results/performance_comparison.png")
    print(" - results/speedup_summary.png")


if __name__ == "__main__":
    main()