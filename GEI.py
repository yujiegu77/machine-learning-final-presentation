from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO

scene = "Coffee_room_01"      # 改場景
name = "video (26)"            # 改影片名稱（不含副檔名）
root = Path(scene)
video = next(root.rglob(name + ".avi"))
ann = next(root.rglob(name + ".txt"))
lines = ann.read_text().splitlines()
has_fall = bool(lines) and "," not in lines[0]
fs, fe = (int(lines[0]), int(lines[1])) if has_fall else (0, 0)
print("有跌倒" if has_fall else "沒有跌倒", fs, fe)

model = YOLO("yolov8n-seg.pt")    # 第一次執行會自動下載
S = 160                           # 輪廓畫布大小（正方形）

def person_canvas(frame):
    r = model(frame, classes=[0], verbose=False)[0]   # 只找「人」
    if r.masks is None:
        return None
    b = r.boxes.conf.argmax().item()
    m = cv2.resize(r.masks.data[b].cpu().numpy(), (frame.shape[1], frame.shape[0]))
    m = (m > 0.5).astype(np.float32)
    ys, xs = np.where(m > 0)
    if len(ys) < 50:
        return None
    crop = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    scale = min(S / h, S / w)                     # 等比例縮放，不讓人變形
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    crop = cv2.resize(crop, (nw, nh))
    canvas = np.zeros((S, S), np.float32)
    y0, x0 = (S - nh) // 2, (S - nw) // 2         # 放在畫布正中央
    canvas[y0:y0 + nh, x0:x0 + nw] = crop
    return canvas

def segment(i):
    if not has_fall:
        return "Whole video (no fall)"
    if i < fs:
        return "Before fall"
    return "During fall" if i <= fe else "After fall (lying)"

buckets = {}
cap = cv2.VideoCapture(str(video), cv2.CAP_MSMF)
i = 0
while True:
    got, frame = cap.read()
    if not got:
        break
    if i % 2 == 0:                                # 每 2 幀取 1 幀
        c = person_canvas(frame)
        if c is not None:
            buckets.setdefault(segment(i), []).append(c)
    i += 1
cap.release()

order = [k for k in ["Before fall", "During fall", "After fall (lying)", "Whole video (no fall)"] if k in buckets]
fig, axes = plt.subplots(1, len(order), figsize=(3.2 * len(order), 3.5))
axes = np.atleast_1d(axes)
for ax, k in zip(axes, order):
    gei = np.mean(buckets[k], axis=0)
    ax.imshow(gei, cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"{k}\n({len(buckets[k])} frames)", fontsize=10)
    ax.axis("off")
plt.tight_layout()
safe = name.replace(" ", "_").replace("(", "").replace(")", "")
plt.savefig(f"gei_{scene}_{safe}.png", dpi=200)
plt.show()