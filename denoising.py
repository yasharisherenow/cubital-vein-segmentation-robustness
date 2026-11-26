import cv2 as cv

median_size = 5

def denoise_image(image, bounds, kernel_size=median_size):
    y0, y1, x0, x1 = bounds
    result = image.copy()
    result[y0:y1, x0:x1] = cv.medianBlur(image[y0:y1, x0:x1], kernel_size)
    return result
