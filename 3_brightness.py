import cv2
import numpy as np

# Load image
img = cv2.imread("banana.jpg")

if img is None:
    print("Error: Image not found")
    exit()

# Resize
img = cv2.resize(img, (500, 400))

# Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Calculate brightness
brightness = np.mean(gray)

print("Brightness:", brightness)

# Simple interpretation
if brightness > 120:
    print("Looks Fresh (approx)")
else:
    print("Looks Rotten (approx)")

# Show images
cv2.imshow("Original", img)
cv2.imshow("Grayscale", gray)

cv2.waitKey(0)
cv2.destroyAllWindows()