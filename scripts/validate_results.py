
from pathlib import Path
import csv

import numpy as np
from PIL import Image


def main():
    folder = Path("results/images")
    rows = []

    print("=" * 65)
    print("PixelGPU - CPU vs GPU Output Validation")
    print("=" * 65)

    for cpu_path in sorted(folder.glob("*_cpu.png")):
        gpu_path = cpu_path.with_name(
            cpu_path.name.replace("_cpu.png", "_gpu.png")
        )

        if not gpu_path.exists():
            print(f"Missing GPU output: {gpu_path.name}")
            continue

        cpu = np.asarray(Image.open(cpu_path), dtype=np.float32)
        gpu = np.asarray(Image.open(gpu_path), dtype=np.float32)

        if cpu.shape != gpu.shape:
            print(f"Shape mismatch: {cpu_path.name}")
            continue

        difference = np.abs(cpu - gpu)

        mae = float(np.mean(difference))
        max_error = float(np.max(difference))
        similarity = (1 - mae / 255) * 100

        status = "PASS" if max_error <= 2 else "REVIEW"

        rows.append({
            "image": cpu_path.name,
            "mean_absolute_error": round(mae, 6),
            "maximum_error": max_error,
            "similarity_percent": round(similarity, 6),
            "status": status
        })

        print(
            f"{cpu_path.stem}: "
            f"Similarity={similarity:.4f}% | "
            f"Max error={max_error:.0f} | {status}"
        )

    if not rows:
        raise RuntimeError("No matching CPU and GPU outputs found.")

    output_path = Path("results/validation.csv")

    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    passed = sum(row["status"] == "PASS" for row in rows)

    print("=" * 65)
    print(f"Validated image pairs: {len(rows)}")
    print(f"Passed: {passed}")
    print(f"Needs review: {len(rows) - passed}")
    print(f"Validation report: {output_path}")


if __name__ == "__main__":
    main()
