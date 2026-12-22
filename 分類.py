from pathlib import Path
import numpy as np
import pandas as pd
from ultralytics import YOLO
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

model = YOLO("yolov8n-pose.pt")

def feats(xy):
    xs, ys = xy[:, 0], xy[:, 1]
    ok = (xs > 0) & (ys > 0)
    if ok.sum() < 3:
        return None
    w = xs[ok].max() - xs[ok].min()
    h = ys[ok].max() - ys[ok].min()
    aspect = w / h if h > 0 else np.nan
    if ok[[5, 6, 11, 12]].all():
        sx, sy = (xs[5] + xs[6]) / 2, (ys[5] + ys[6]) / 2
        hx, hy = (xs[11] + xs[12]) / 2, (ys[11] + ys[12]) / 2
        angle = np.degrees(np.arctan2(abs(sx - hx), abs(sy - hy)))
    else:
        angle = np.nan
    return aspect, angle

def extract(folder):
    rows = []
    for p in sorted(Path(folder).glob("*.jpg")):
        r = model(str(p), verbose=False)[0]
        if r.keypoints is None or len(r.keypoints.xy) == 0:
            print("沒偵測到人：", p.name)
            continue
        best = r.boxes.conf.argmax().item()
        f = feats(r.keypoints.xy[best].cpu().numpy())
        if f is None:
            continue
        rows.append({"image": p.name,
                     "y": 1 if p.name.startswith("fall") else 0,
                     "aspect": f[0], "torso_angle": f[1]})
    return pd.DataFrame(rows)

train = extract("fall_dataset/images/train")
val = extract("fall_dataset/images/val")
train.to_csv("features_train2.csv", index=False, encoding="utf-8-sig")
val.to_csv("features_val.csv", index=False, encoding="utf-8-sig")
print("train", len(train), "val", len(val))
print("val 類別數量：", val["y"].value_counts().to_dict())

cols = ["aspect", "torso_angle"]
med = train[cols].median()          # 缺值用訓練集中位數補
Xtr, ytr = train[cols].fillna(med), train["y"]
Xva, yva = val[cols].fillna(med), val["y"]

for name, clf in [("Logistic Regression", LogisticRegression()),
                  ("Random Forest", RandomForestClassifier(n_estimators=200, random_state=0))]:
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xva)
    print("\n==", name, "==")
    print("驗證集準確率：", round(accuracy_score(yva, pred), 3))
    print(confusion_matrix(yva, pred))      # 列=真實(0非跌倒,1跌倒) 欄=預測
    print(classification_report(yva, pred, target_names=["not fallen", "fall"]))