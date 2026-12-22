import math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from ultralytics import YOLO

cols = ["aspect", "torso_angle"]
train = pd.read_csv("features_train2.csv")
val = pd.read_csv("features_val.csv")
med = train[cols].median()          # 缺值用訓練集中位數補

# 訓練 Logistic Regression，對驗證集預測
clf = LogisticRegression().fit(train[cols].fillna(med), train["y"])
val["prob_fall"] = clf.predict_proba(val[cols].fillna(med))[:, 1]
val["pred"] = (val["prob_fall"] >= 0.5).astype(int)

# 挑出判錯的
wrong = val[val["pred"] != val["y"]].copy()
wrong["type"] = np.where(wrong["y"] == 1, "missed fall (FN)", "false alarm (FP)")
print("判錯共", len(wrong), "張")
print(wrong[["image", "type", "aspect", "torso_angle", "prob_fall"]].round(2).to_string(index=False))
wrong.to_csv("misclassified.csv", index=False, encoding="utf-8-sig")

# 把判錯的圖（畫上 YOLO 骨架）排在一起
if len(wrong) > 0:
    model = YOLO("yolov8n-pose.pt")
    n = len(wrong)
    ncol = 4
    nrow = math.ceil(n / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 4 * nrow))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    for ax, (_, row) in zip(axes, wrong.iterrows()):
        path = Path("fall_dataset/images/val") / row["image"]
        r = model(str(path), verbose=False)[0]
        ax.imshow(r.plot()[:, :, ::-1])      # BGR 轉 RGB
        ax.set_title(f"{row['image']}\n{row['type']}\n"
                     f"angle={row['torso_angle']:.0f}, aspect={row['aspect']:.2f}",
                     fontsize=9)
    plt.tight_layout()
    plt.savefig("misclassified.png", dpi=150)
    plt.show()