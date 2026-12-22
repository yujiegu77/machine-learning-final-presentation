from pathlib import Path
import pandas as pd
from ultralytics import YOLO

model = YOLO("yolov8n-pose.pt")
folder = Path("fall_dataset/images/train")

rows = []
for p in sorted(folder.glob("*.jpg")):
    r = model(str(p), verbose=False)[0]
    if r.keypoints is None or len(r.keypoints.xy) == 0:
        print("沒偵測到人：", p.name)
        continue
    # 有多人時，取信心分數最高的那一個
    best = r.boxes.conf.argmax().item()
    xy = r.keypoints.xy[best].tolist()   # 17 個 [x, y]
    row = {"image": p.name,
           "label": "fall" if p.name.startswith("fall") else "normal"}
    for i, (x, y) in enumerate(xy):
        row[f"x{i}"] = x
        row[f"y{i}"] = y
    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv("keypoints_train.csv", index=False, encoding="utf-8-sig")
print("完成，共", len(df), "張，沒偵測到的不計入")