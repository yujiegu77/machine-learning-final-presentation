from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

scene = "Coffee_room_01"
name = "video (1)"                      # 可換成其他有跌倒的影片
root = Path(scene)
video = next(root.rglob(name + ".avi"))
ann = next(root.rglob(name + ".txt"))
lines = ann.read_text().splitlines()
fs, fe = int(lines[0]), int(lines[1])
picks = [max(fs - 15, 0), fs, (fs + fe) // 2, fe, fe + 25]   # 跌倒前、開始、中間、結束、躺著

model = YOLO("yolov8n-pose.pt")
cap = cv2.VideoCapture(str(video), cv2.CAP_MSMF)
panels, i = [], 0
while len(panels) < len(picks):
    got, frame = cap.read()
    if not got:
        break
    if i in picks:
        r = model(frame, verbose=False)[0]
        panels.append(cv2.resize(r.plot(boxes=False, labels=False), (320, 240)))
    i += 1
cap.release()
cv2.imwrite("cover_real.png", np.hstack(panels))
print("完成，共", len(panels), "張")