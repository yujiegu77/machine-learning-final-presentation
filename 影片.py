from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO

scene = "Coffee_room_01"      # 改場景
name = "video (1)"            # 改影片名稱（不含副檔名）
root = Path(scene)
video = next(root.rglob(name + ".avi"))
ann = next(root.rglob(name + ".txt"))
lines = ann.read_text().splitlines()
fall_start, fall_end = int(lines[0]), int(lines[1])
print("跌倒區段（幀）：", fall_start, "到", fall_end)

model = YOLO("yolov8n-pose.pt")
cap = cv2.VideoCapture(str(video), cv2.CAP_MSMF)
fps = cap.get(cv2.CAP_PROP_FPS) or 25
rows, i = [], 0
while True:
    got, frame = cap.read()
    if not got:
        break
    r = model(frame, verbose=False)[0]
    if r.keypoints is not None and len(r.keypoints.xy) > 0:
        b = r.boxes.conf.argmax().item()
        xy = r.keypoints.xy[b].cpu().numpy()
        xs, ys = xy[:, 0], xy[:, 1]
        valid = (xs > 0) & (ys > 0)
        if valid[[5, 6, 11, 12]].all():
            sx, sy = (xs[5] + xs[6]) / 2, (ys[5] + ys[6]) / 2
            hx, hy = (xs[11] + xs[12]) / 2, (ys[11] + ys[12]) / 2
            angle = np.degrees(np.arctan2(abs(sx - hx), abs(sy - hy)))
            rows.append({"frame": i, "t": i / fps,
                         "hip_y": hy / frame.shape[0], "torso_angle": angle})
    i += 1
cap.release()

df = pd.DataFrame(rows)
safe = name.replace(" ", "_").replace("(", "").replace(")", "")
df.to_csv(f"pose_{scene}_{safe}.csv", index=False)

fig, ax = plt.subplots(2, 1, sharex=True, figsize=(8, 5))
ax[0].plot(df.t, df.hip_y)
ax[0].set_ylabel("Hip y / frame height (larger = lower)")
ax[1].plot(df.t, df.torso_angle)
ax[1].set_ylabel("Torso angle (deg)")
ax[1].set_xlabel("Time (s)")
for a in ax:
    a.axvspan(fall_start / fps, fall_end / fps, color="red", alpha=0.2, label="Fall (annotated)")
ax[0].legend()
plt.savefig(f"pose_{scene}_{safe}.png", dpi=150)
plt.show()