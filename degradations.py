import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

path = (
    r"C:\Users\yasha\Downloads\final_dataset"
    r"\final_dataset\preprocessed_images\0.png"
)
image = np.array(Image.open(path).convert("L"))
kernel = np.array([
    [1,2,1],
    [2,4,2],
    [1,2,1]
])/16
padded_image = np.pad(image, 1, mode="edge")
neighbourhood = padded_image[0:3, 0:3]
weighted_pixel_value = neighbourhood * kernel
first_blurred_pixel = np.sum(weighted_pixel_value)
print("Neighbourhood:")
print(neighbourhood)

print("Weighted pixels:")
print(weighted_pixel_value)

print("First blurred pixel:", first_blurred_pixel)

print("Padded dimensions:", padded_image.shape)
print("dimension size", image.shape)
print("kernel size", kernel.shape)
print("kernel sum", np.sum(kernel))
print("weighted pixel value", weighted_pixel_value)
print("first blurred pixel", first_blurred_pixel)
print("kernel", kernel)

height, width = image.shape
blurred_image = np.zeros((height, width))
for y in range(height):
    for x in range(width):
        neighbourhood = padded_image[y:y+3, x:x+3]
        weighted_pixel_value = neighbourhood * kernel
        blurred_pixel_value = np.sum(weighted_pixel_value)
        blurred_image[y, x] = blurred_pixel_value

print("Blurred image:")
print(blurred_image)

fig,axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(image, cmap='gray', vmin=0, vmax=255)
axes[0].set_title('Original Image')
axes[1].imshow(blurred_image, cmap='gray', vmin=0, vmax=255)
axes[1].set_title('Blurred Image')
plt.show()