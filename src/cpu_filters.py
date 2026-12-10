import numpy as np
from scipy import ndimage


def grayscale(image: np.ndarray) -> np.ndarray:
    gray = (
        0.299 * image[:, :, 0] +
        0.587 * image[:, :, 1] +
        0.114 * image[:, :, 2]
    )
    return np.clip(gray, 0, 255).astype(np.uint8)


def brightness(image: np.ndarray, value: int = 30) -> np.ndarray:
    result = image.astype(np.int16) + value
    return np.clip(result, 0, 255).astype(np.uint8)


def contrast(image: np.ndarray, factor: float = 1.2) -> np.ndarray:
    result = (image.astype(np.float32) - 128.0) * factor + 128.0
    return np.clip(result, 0, 255).astype(np.uint8)



def gaussian_blur(image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    image = image.astype(np.float32)

    if image.ndim == 3:
        channels = [
            ndimage.gaussian_filter(image[:, :, c], sigma=sigma)
            for c in range(3)
        ]
        result = np.stack(channels, axis=2)
    else:
        result = ndimage.gaussian_filter(image, sigma=sigma)

    return np.clip(result, 0, 255).astype(np.uint8)




def sobel_edge(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        rgb = image.astype(np.int32)

        image = (
            299 * rgb[:, :, 0]
            + 587 * rgb[:, :, 1]
            + 114 * rgb[:, :, 2]
        ) // 1000

    image = image.astype(np.float32)

    dx = ndimage.sobel(image, axis=1, mode="reflect")
    dy = ndimage.sobel(image, axis=0, mode="reflect")

    mag = np.sqrt(dx ** 2 + dy ** 2)
    maximum = float(mag.max())

    if maximum == 0:
        return np.zeros(image.shape, dtype=np.uint8)

    mag = (mag / maximum) * 255.0

    return np.clip(mag, 0, 255).astype(np.uint8)
