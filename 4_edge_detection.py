import cv2
import numpy as np

img = cv2.imread("banana.jpg")

if img is None:
    print("Error loading image")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

edges = cv2.Canny(gray, 100, 200)

edge_count = np.sum(edges > 0)

print("Edge Count:", edge_count)

cv2.imshow("Original", img)
cv2.imshow("Edges", edges)

cv2.waitKey(0)
cv2.destroyAllWindows()