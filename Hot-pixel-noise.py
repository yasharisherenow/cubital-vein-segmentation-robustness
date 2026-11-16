import numpy as np
import matplotlib.pyplot as plt
import cv2 as cv
path =r"C:\Users\yasha\Downloads\final_dataset\final_dataset\nir_images\0.png"
def add_hot_pixel_noise(image, noise_amount):
    result = image.copy()
    random_values = np.random.default_rng(42).random(image.shape[:2])
    result[random_values < noise_amount] = 255
    return result
original_image = cv.imread(path)
noisy_image = add_hot_pixel_noise(original_image, noise_amount=0.001)
cv.imshow('Original Image', original_image)
cv.imshow('Noisy Image', noisy_image)
cv.waitKey(0)
cv.destroyAllWindows()