import numpy as np
import matplotlib.pyplot as plt
import cv2 as cv
path = r"C:\Users\talir\Desktop\final_dataset\nir_images\0.png"
def add_hot_pixel_noise(image,noise_amount):
    result = image.copy()
    random_values = np.empty(image.shape[:2], dtype=np.float32)
    cv.setRNGSeed(42)
    cv.randu(random_values, 0, 1)
    result[random_values < noise_amount] = 255
    return result
original_image = cv.imread(path)
intensities = {"low": 0.001, "medium": 0.005, "high": 0.01}
cv.imshow('Original Image', original_image)
for intensity, noise_amount in intensities.items():
    noisy_image = add_hot_pixel_noise(original_image, noise_amount)
    cv.imshow(f'Hot pixels {intensity} ({noise_amount:.1%})', noisy_image)
cv.waitKey(0)
cv.destroyAllWindows()
