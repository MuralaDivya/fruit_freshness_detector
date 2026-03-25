import cv2

img = cv2.imread("banana.jpg")

if img is None:
    print("Error: Image not found")
    exit()

# Create resizable window FIRST
cv2.namedWindow("Image", cv2.WINDOW_NORMAL)

# Resize image to fit screen nicely
screen_width = 800
h, w = img.shape[:2]
scale = screen_width / w
img = cv2.resize(img, (int(w * scale), int(h * scale)))

cv2.imshow("Image", img)

cv2.waitKey(0)
cv2.destroyAllWindows()