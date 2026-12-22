"""
跌倒機率預測：圖片（單張）與影片（逐幀）
使用方式：把下列 4 個 CSV 和本檔案放在同一個資料夾，執行  python fall_probability.py
  features_train2.csv  features_val.csv  video_features.csv
需要套件：pip install pandas numpy scikit-learn matplotlib
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (accuracy_score, roc_auc_score, brier_score_loss,
                             confusion_matrix, precision_score, recall_score)

DATA_DIR = "."          # CSV 所在資料夾，需要時改這裡
OUT_DIR = "output"      # 結果輸出資料夾
os.makedirs(OUT_DIR, exist_ok=True)

# 中文字型（Windows / Mac / Linux 依序嘗試）
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

read = lambda f: pd.read_csv(os.path.join(DATA_DIR, f), encoding="utf-8-sig")

# =====================================================
# 一、圖片：一張圖 → 一個跌倒機率
# =====================================================
train, val = read("features_train2.csv"), read("features_val.csv")
FEATS = ["aspect", "torso_angle"]          # 身體寬高比、軀幹傾斜角

models = {
    "Logistic Regression": make_pipeline(SimpleImputer(strategy="median"),
                                         LogisticRegression(max_iter=1000)),
    "Random Forest": make_pipeline(SimpleImputer(strategy="median"),
                                   RandomForestClassifier(300, random_state=0)),
}

img = pd.DataFrame({"image": val["image"], "y": val["y"]})
for name, m in models.items():
    m.fit(train[FEATS], train["y"])
    p = m.predict_proba(val[FEATS])[:, 1]          # 第 2 欄 = 跌倒機率
    img[name] = p
    tn, fp, fn, tp = confusion_matrix(val["y"], p >= 0.5).ravel()
    print(f"[圖片] {name}: 準確率={accuracy_score(val['y'], p >= .5):.3f} "
          f"AUC={roc_auc_score(val['y'], p):.3f} Brier={brier_score_loss(val['y'], p):.3f} "
          f"漏判={fn} 誤報={fp} | 平均機率 跌倒={p[val['y']==1].mean():.2f} "
          f"非跌倒={p[val['y']==0].mean():.2f}")
img.to_csv(os.path.join(OUT_DIR, "image_val_probabilities.csv"), index=False, encoding="utf-8-sig")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, name in zip(axes, models):
    ax.hist(img[name][img.y == 0], bins=10, range=(0, 1), alpha=.7, label="非跌倒", color="#2a9d8f")
    ax.hist(img[name][img.y == 1], bins=10, range=(0, 1), alpha=.7, label="跌倒", color="#e76f6f")
    ax.axvline(.5, ls="--", c="k"); ax.set_title(name); ax.set_xlabel("預測跌倒機率")
axes[0].set_ylabel("圖片數"); axes[0].legend()
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "image_probability_hist.png"), dpi=150); plt.close()

# =====================================================
# 二、影片：每一幀 → 一個跌倒機率（加入時間變化）
# =====================================================
d = read("video_features.csv")
d["vid"] = d["scene"] + "_" + d["video"]
d = d.sort_values(["vid", "frame"]).reset_index(drop=True)

STEP = 6   # 約 0.5 秒（取樣間隔約 0.08 秒）
g = d.groupby("vid")
d["d_angle"] = g["torso_angle"].diff(STEP).fillna(0)   # 軀幹角度變化
d["d_hip"] = g["hip_y"].diff(STEP).fillna(0)           # 髖部高度變化

STATIC = ["torso_angle", "aspect", "hip_y"]
TEMPORAL = STATIC + ["d_angle", "d_hip"]

def predict_oof(feats):
    """以『影片』為單位做 5 折，每一幀的機率都來自沒看過該影片的模型"""
    p = np.zeros(len(d))
    for tr, te in GroupKFold(5).split(d, groups=d["vid"]):
        m = RandomForestClassifier(300, min_samples_leaf=5, class_weight="balanced",
                                   random_state=0, n_jobs=-1)
        m.fit(d.loc[tr, feats], d.loc[tr, "is_fall"])
        p[te] = m.predict_proba(d.loc[te, feats])[:, 1]
    return p

d["p_static"] = predict_oof(STATIC)
d["p"] = predict_oof(TEMPORAL)
d["p_smooth"] = d.groupby("vid")["p"].transform(lambda s: s.rolling(5, min_periods=1).mean())

for col, name in [("p_static", "只用當前姿勢"), ("p", "加入時間變化"), ("p_smooth", "時間變化＋平滑")]:
    print(f"[影片] {name}: AUC={roc_auc_score(d['is_fall'], d[col]):.3f} "
          f"Brier={brier_score_loss(d['is_fall'], d[col]):.3f}")

print("[影片] 門檻  precision  recall（平滑後，逐幀）")
for t in [.3, .5, .7, .8, .9]:
    print(f"        {t:.1f}   {precision_score(d['is_fall'], d['p_smooth'] >= t):.2f}      "
          f"{recall_score(d['is_fall'], d['p_smooth'] >= t):.2f}")

d.to_csv(os.path.join(OUT_DIR, "video_frame_probabilities.csv"), index=False, encoding="utf-8-sig")

# 機率曲線：2 支跌倒影片 + 2 支沒跌倒影片（想看別支就改這裡的影片名稱）
has_fall = d.groupby("vid")["is_fall"].max()
pick = list(has_fall[has_fall == 1].index[[0, 40]]) + list(has_fall[has_fall == 0].index[[0, 5]])

fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharey=True)
for ax, v in zip(axes.ravel(), pick):
    s = d[d.vid == v]
    ax.plot(s["t"], s["p"], c="#bbb", lw=1, label="逐幀機率")
    ax.plot(s["t"], s["p_smooth"], c="#1d3557", lw=2, label="平滑後")
    f = s[s.is_fall == 1]
    if len(f):
        ax.axvspan(f["t"].min(), f["t"].max(), color="#e76f6f", alpha=.2, label="標註跌倒")
    ax.axhline(.5, ls="--", c="k", lw=.8); ax.set_title(v, fontsize=10); ax.set_ylim(0, 1)
for ax in axes[1]: ax.set_xlabel("時間 (秒)")
for ax in axes[:, 0]: ax.set_ylabel("當前跌倒機率")
axes[0, 0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "video_probability_curves.png"), dpi=150); plt.close()
print("完成，結果在", os.path.abspath(OUT_DIR))