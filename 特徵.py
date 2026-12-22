import numpy as np
import pandas as pd

df = pd.read_csv("keypoints_train.csv")

def feats(r):
    xs = np.array([r[f"x{i}"] for i in range(17)])
    ys = np.array([r[f"y{i}"] for i in range(17)])
    ok = (xs > 0) & (ys > 0)            # 沒偵測到的點座標是 0
    w = xs[ok].max() - xs[ok].min()
    h = ys[ok].max() - ys[ok].min()
    aspect = w / h if h > 0 else np.nan  # 身體寬高比，跌倒時會變大
    if ok[[5, 6, 11, 12]].all():         # 雙肩、雙髖都要偵測到
        sx, sy = (xs[5] + xs[6]) / 2, (ys[5] + ys[6]) / 2
        hx, hy = (xs[11] + xs[12]) / 2, (ys[11] + ys[12]) / 2
        angle = np.degrees(np.arctan2(abs(sx - hx), abs(sy - hy)))
    else:
        angle = np.nan                   # 軀幹與垂直線的夾角
    return pd.Series({"aspect": aspect, "torso_angle": angle})

df = pd.concat([df, df.apply(feats, axis=1)], axis=1)
print(df.groupby("label")[["aspect", "torso_angle"]].describe().T)
df.to_csv("features_train.csv", index=False, encoding="utf-8-sig")