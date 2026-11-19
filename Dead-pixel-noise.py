import numpy as np
import cv2 as cv

path = r"C:\Users\yasha\Downloads\final_dataset\final_dataset\nir_images\0.png"

def add_dead_pixel_noise(image, noise_amount):
    result = image.copy()
    random_values = np.random.default_rng(42).random(image.shape[:2])
    result[random_values < noise_amount] = 0
    return result

original_image = cv.imread(path)
intensities = {"low": 0.001, "medium": 0.005, "high": 0.01}

cv.imshow("Original Image", original_image)
for intensity, noise_amount in intensities.items():
    noisy_image = add_dead_pixel_noise(original_image, noise_amount)
    cv.imshow(f"Dead pixels {intensity} ({noise_amount:.1%})", noisy_image)
cv.waitKey(0)
cv.destroyAllWindows()
