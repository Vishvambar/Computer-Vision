import cv2
import numpy as np 
import matplotlib.pyplot as plt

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


normalized_image = image.astype(np.float32)/255.0

print("-------After Normalisation--------")

print("Shape:", normalized_image.shape)
print("Data type:", normalized_image.dtype)
print("Minimum:", np.min(normalized_image))
print("Maximum:", np.max(normalized_image))
print("Mean:", np.mean(normalized_image))
print("Standard deviation:", np.std(normalized_image))

print("Original first pixel:", image[0, 0])
print("Normalized first pixel:", normalized_image[0, 0])


dark_image = image.astype(np.float32)

dark_image = (dark_image/255.0)*80+20

unit_scaling = dark_image / 255.0

min_val = np.min(dark_image)
max_val = np.max(dark_image)

minmax_image = (
    (dark_image-min_val)/(max_val-min_val)
)


# Print statistics
for name, img in [
    ("Dark Image", dark_image),
    ("Unit Scaling", unit_scaling),
    ("Min-Max", minmax_image)
]:
    print("\n", name)
    print("Minimum:", np.min(img))
    print("Maximum:", np.max(img))
    print("Mean:", np.mean(img))
    print("Standard deviation:", np.std(img))

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

images = [
    image.astype(np.float32) / 255.0,
    minmax_image,
    unit_scaling
]

titles = [
    "Original Image",
    "Dark Image - Min-Max",
    "Dark Image - Unit Scaling"
]

for ax, img, title in zip(axes, images, titles):

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    ax.imshow(rgb)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.show()


fig, axes = plt.subplots(1, 3, figsize=(15, 4))

images = [
    image.astype(np.float32) / 255.0,
    minmax_image,
    unit_scaling
]

titles = [
    "Original",
    "Min-Max Normalization",
    "Unit Scaling"
]

colors = ["blue", "green", "red"]

for ax, img, title, color in zip(
    axes, images, titles, colors
):
    ax.hist(
        img.ravel(),
        bins=256,
        range=(0, 1),
        color=color,
        alpha=0.7
    )

    ax.set_title(title)
    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Frequency")
    ax.set_xlim(0, 1)

plt.tight_layout()
plt.show()


# Create a copy
outlier_image = dark_image.copy()

# Introduce one white pixel
outlier_image[0, 0] = [255, 255, 255]

print("Before outlier")
print("Min:", np.min(dark_image))
print("Max:", np.max(dark_image))

print("After outlier")
print("Min:", np.min(outlier_image))
print("Max:", np.max(outlier_image))

# Min-Max normalization
outlier_normalized = (
    (outlier_image - np.min(outlier_image)) /
    (np.max(outlier_image) - np.min(outlier_image))
)

print("Without outlier STD:", np.std(minmax_image))
print("With outlier STD:", np.std(outlier_normalized))

fig, axes = plt.subplots(1, 3, figsize=(12, 6))

axes[0].imshow(
    cv2.cvtColor(minmax_image, cv2.COLOR_BGR2RGB)
)

axes[0].set_title("Min-Max Without Outlier")

axes[1].imshow(
    cv2.cvtColor(outlier_normalized, cv2.COLOR_BGR2RGB)
)

axes[1].set_title("Min-Max With One Outlier")

axes[2].imshow(
    cv2.cvtColor(outlier_image, cv2.COLOR_BGR2RGB)
)

axes[2].set_title("Outlier Image")




for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()