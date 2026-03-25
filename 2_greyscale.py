import cv2

# Load image
img = cv2.imread("banana.jpg")

if img is None:
    print("Error: Image not found")
    exit()

# Resize
img = cv2.resize(img, (500, 400))

# Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Show images
cv2.imshow("Original", img)
cv2.imshow("Grayscale", gray)

cv2.waitKey(0)
cv2.destroyAllWindows()