import cv2
import os

video_path = "data/Oculus_20230110_135213_exported.mp4"
output_folder = "frames"
os.makedirs(output_folder, exist_ok=True)

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("Error opening video.")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
extract_rate = 5   # frames per second
interval = int(fps / extract_rate)

count = 0
saved = 0

print("Extracting frames...")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    if count % interval == 0:
        cv2.imwrite(f"{output_folder}/frame_{saved:05d}.jpg", frame)
        saved += 1
    count += 1

cap.release()
print("Done! Extracted:", saved, "frames.")
