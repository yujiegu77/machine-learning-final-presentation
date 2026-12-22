from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

SCENES = ["Coffee_room_01", "Coffee_room_02", "Home_01", "Home_02"]
STRIDE = 2          # 每 2 幀取 1 幀，加快速度；要全部幀就改成 1
MAX_VIDEOS = None   # 先測試可改成 3，之後改回 None 跑全部

model = YOLO("yolov8n-pose.pt")
rows = []
count = 0
for scene in SCENES:
    root = Path(scene)
    for video in sorted(root.rglob("*.avi")):
        ann = next(root.rglob(video.stem + ".txt"), None)
        if ann is None:
            continue
        lines = ann.read_text().splitlines()
        if not lines or "," in lines[0]:
            fs, fe = 0, 0  # 沒有跌倒的影片
        else:
            fs, fe = int(lines[0]), int(lines[1])
        cap = cv2.VideoCapture(str(video), cv2.CAP_MSMF)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        i = 0
        while True:
            got, frame = cap.read()
            if not got:
                break
            if i % STRIDE == 0:
                r = model(frame, verbose=False)[0]
                if r.keypoints is not None and len(r.keypoints.xy) > 0:
                    b = r.boxes.conf.argmax().item()
                    xy = r.keypoints.xy[b].cpu().numpy()
                    xs, ys = xy[:, 0], xy[:, 1]
                    valid = (xs > 0) & (ys > 0)
                    if valid[[5, 6, 11, 12]].all():
                        sx, sy = (xs[5] + xs[6]) / 2, (ys[5] + ys[6]) / 2
                        hx, hy = (xs[11] + xs[12]) / 2, (ys[11] + ys[12]) / 2
                        w = xs[valid].max() - xs[valid].min()
                        h = ys[valid].max() - ys[valid].min()
                        rows.append({
                            "scene": scene, "video": video.stem, "frame": i, "t": i / fps,
                            "hip_y": hy / frame.shape[0],
                            "torso_angle": np.degrees(np.arctan2(abs(sx - hx), abs(sy - hy))),
                            "aspect": w / h if h > 0 else np.nan,
                            "is_fall": int(fs > 0 and fs <= i <= fe)})
            i += 1
        cap.release()
        count += 1
        print(scene, video.stem, "完成", count, flush=True)
        pd.DataFrame(rows).to_csv("video_features.csv", index=False, encoding="utf-8-sig")
        if MAX_VIDEOS and count >= MAX_VIDEOS:
            break
    if MAX_VIDEOS and count >= MAX_VIDEOS:
        break
print("全部完成，共", len(rows), "筆")