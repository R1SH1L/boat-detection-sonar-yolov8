import cv2
import os
import numpy as np
from tqdm import tqdm

input_folder = "frames"
output_folder = "preprocessed"
os.makedirs(output_folder, exist_ok=True)

print("Preprocessing frames...")

for file in tqdm(sorted(os.listdir(input_folder))):
    if not file.endswith(".jpg"):
        continue

    path = os.path.join(input_folder, file)
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    # 1. Denoise (bilateral)
    den = cv2.bilateralFilter(img, 7, 75, 75)

    # 2. Contrast enhancement (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enh = clahe.apply(den)

    # 3. Light sharpening
    kernel = np.array([[0,-1,0],
                       [-1,5,-1],
                       [0,-1,0]], np.float32)
    sharp = cv2.filter2D(enh, -1, kernel)

    cv2.imwrite(os.path.join(output_folder, file), sharp)

print("Preprocessing complete!")
