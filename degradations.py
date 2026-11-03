import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

path = (
    r"C:\Users\yasha\Downloads\final_dataset"
    r"\final_dataset\preprocessed_images\0.png"
)
image = np.array(Image.open(path).convert("L"))
sigmas= [3, 5, 7]
def gaussian_blur(image, sigma):
    radius = int(3 * sigma)
    kernel_size = 2 * radius + 1
    y, x = np.mgrid[-radius:radius+1, -radius:radius+1]
    kernel = (
        1 / (2 * np.pi * sigma**2)
    ) * np.exp(
        -(x**2 + y**2) / (2 * sigma**2)
    )
    kernel /= np.sum(kernel)
    padded_image = np.pad(image, radius, mode="edge")
    height, width = image.shape
    blurred_image = np.zeros((height, width))
    for y in range(height):
        for x in range(width):
            neighbourhood = padded_image[y:y+kernel_size, x:x+kernel_size]
            weighted_sum = np.sum(neighbourhood * kernel)
            blurred_image[y, x] = weighted_sum
    return blurred_image
fig, axes = plt.subplots(1, len(sigmas) + 1, figsize=(15, 5))
axes[0].imshow(image, cmap="gray", vmin=0, vmax=255)
axes[0].set_title("Original Image")
axes[0].axis("off")
for i, sigma in enumerate(sigmas, start=1):
    blurred_image = gaussian_blur(image, sigma)
    axes[i].imshow(blurred_image, cmap="gray", vmin=0, vmax=255)
    axes[i].set_title(f"Blurred Image (σ={sigma})")
    axes[i].axis("off")
plt.tight_layout()
plt.show()