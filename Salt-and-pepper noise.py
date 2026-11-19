import numpy as np
import matplotlib.pyplot as plt
import cv2 as cv
path = (
    r"C:\Users\yasha\Downloads\final_dataset"
    r"\final_dataset\preprocessed_images\0.png"
)
def add_impulse_noise(image,noise_amount):
    result = image.copy()
    random_values = np.empty(image.shape[:2], dtype=np.float32)
    cv.setRNGSeed(42)
    cv.randu(random_values, 0, 1)
    result[random_values < noise_amount / 2] = 0
    result[random_values >= 1 - noise_amount / 2] = 255
    return result
original_image = cv.imread(path)
intensities = {"low": 0.001, "medium": 0.005, "high": 0.01}
cv.imshow('Original Image', original_image)
for intensity, noise_amount in intensities.items():
    noisy_image = add_impulse_noise(original_image, noise_amount)
    cv.imshow(f'Salt and pepper {intensity} ({noise_amount:.1%})', noisy_image)
cv.waitKey(0)
cv.destroyAllWindows()
