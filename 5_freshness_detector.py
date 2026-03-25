import cv2
import numpy as np

# Load image
img = cv2.imread("banana.jpg")

# Check if image loaded
if img is None:
    print("Error: Image not found")
    exit()

# Resize image (fix zoom issue)
img = cv2.resize(img, (500, 400))

# Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Calculate brightness
brightness = np.mean(gray)

# Edge detection
edges = cv2.Canny(gray, 100, 200)
edge_count = np.sum(edges > 0)

# Print values
print("Brightness:", brightness)
print("Edge Count:", edge_count)

# Decision logic
if brightness > 120 and edge_count < 5000:
    result = "Fresh ✅"
else:
    result = "Rotten ❌"

print("Result:", result)

# Show images
cv2.namedWindow("Original", cv2.WINDOW_NORMAL)
cv2.namedWindow("Edges", cv2.WINDOW_NORMAL)

cv2.imshow("Original", img)
cv2.imshow("Edges", edges)

cv2.waitKey(0)
cv2.destroyAllWindows()