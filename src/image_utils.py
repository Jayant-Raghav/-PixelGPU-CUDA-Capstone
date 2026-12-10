from pathlib import Path
from PIL import Image
import numpy as np

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def list_images(input_dir: str):
    input_path = Path(input_dir)
    return [
        path for path in sorted(input_path.iterdir())
        if path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]


def load_image(image_path: str) -> np.ndarray:
    image = Image.open(image_path).convert("RGB")
    return np.array(image, dtype=np.uint8)


def save_image(array: np.ndarray, output_path: str):
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    if array.ndim == 2:
        image = Image.fromarray(array.astype(np.uint8), mode="L")
    else:
        image = Image.fromarray(array.astype(np.uint8), mode="RGB")

    image.save(output_file)


def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)