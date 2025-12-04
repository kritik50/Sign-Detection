import cv2
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import math
import time

# Initialize webcam
cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)

offset = 20
imgSize = 300
counter = 0

# Folder where images will be saved
folder = r"D:\Course\PyProjects\Sign-Detection\Data\Peace"

cv2.destroyAllWindows()   # Reset all windows

# Pre-position windows (clean UI)
cv2.namedWindow("Image")
cv2.moveWindow("Image", 100, 100)

cv2.namedWindow("ImageCrop")
cv2.moveWindow("ImageCrop", 500, 100)

cv2.namedWindow("ImageWhite")
cv2.moveWindow("ImageWhite", 900, 100)

while True:
    success, img = cap.read()
    if not success:
        continue

    # 🔥 IMPORTANT: Turn off MediaPipe drawing
    hands, img = detector.findHands(img, draw=False)

    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']

        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255

        # Crop hand with padding
        imgCrop = img[y - offset : y + h + offset,
                      x - offset : x + w + offset]

        if imgCrop.size == 0:
            continue

        aspectRatio = h / w

        # CASE 1: Hand is taller than wide
        if aspectRatio > 1:
            k = imgSize / h
            wCal = math.ceil(k * w)
            imgResize = cv2.resize(imgCrop, (wCal, imgSize))
            wGap = math.ceil((imgSize - wCal) / 2)
            imgWhite[:, wGap:wGap + wCal] = imgResize

        # CASE 2: Hand is wider than tall
        else:
            k = imgSize / w
            hCal = math.ceil(k * h)
            imgResize = cv2.resize(imgCrop, (imgSize, hCal))
            hGap = math.ceil((imgSize - hCal) / 2)
            imgWhite[hGap:hGap + hCal, :] = imgResize

        # Show cropped and processed images
        cv2.imshow("ImageCrop", imgCrop)
        cv2.imshow("ImageWhite", imgWhite)

    # Show main webcam feed
    cv2.imshow("Image", img)

    key = cv2.waitKey(1)

    # Save image on pressing 's'
    if key == ord('s'):
        counter += 1
        cv2.imwrite(f"{folder}/Image_{time.time()}.jpg", imgWhite)
        print(f"Saved: {counter}")

