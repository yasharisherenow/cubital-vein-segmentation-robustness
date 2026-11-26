import numpy as np
import cv2 as cv
from pathlib import Path

path = Path(__file__).resolve().parent / "evaluation_images/hot_pixel/low/muestra_0.png"

def add_dead_pixel_noise(image, noise_amount, roi, seed=42):
    result = image.copy()

    y, x = np.where(roi)
    count = int(round(len(y) * noise_amount))

    rng = np.random.default_rng(seed)
    selected = rng.choice(len(y), size=count, replace=False)

    result[y[selected], x[selected]] = 0
    return result

intensities = {"low": 0.01, "medium": 0.05, "high": 0.10}

def main():
    original_image = cv.imread(str(path), cv.IMREAD_GRAYSCALE)[0:1080, 540:1620]
    roi = np.ones(original_image.shape, dtype=bool)

    cv.imshow("Original Image", original_image)
    for intensity, noise_amount in intensities.items():
        noisy_image = add_dead_pixel_noise(original_image, noise_amount, roi)
        cv.imshow(f"Dead pixels {intensity} ({noise_amount:.1%})", noisy_image)
    cv.waitKey(0)
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
