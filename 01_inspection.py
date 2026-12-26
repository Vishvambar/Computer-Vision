import cv2
import numpy as np 

image = cv2.imread("images/image.jpg")

if image is None : 
    raise FileNotFoundError("Image Not Found")

print(f"Data type : {type(image)} ")
print(f"shape : {image.shape}")
print(f"pixel dtype : {image.dtype}")
print(f"Dimensions: {image.ndim}")
print(f"Image size :{image.size}")

print(f"Minimum Pxl value : {np.min(image)}")
print(f"Maximum pxl value : {np.max(image)}")
print(f"Mean pxl value {np.mean(image)}")
print(f"std {np.std(image)}")
print(f"first pixel {image[0,0]}")