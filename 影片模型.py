"""
影片跌倒機率（還原報告設定：Logistic Regression，以影片為單位 5 折交叉驗證）
放在與 video_features.csv 同一資料夾，執行：python video_probability_logistic.py
需要：pandas numpy scikit-learn matplotlib
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, brier_score_loss, confusion_matrix

DATA_DIR, OUT_DIR = ".", "output_video"
LOOKBACK_SEC = 0.5          # 回看多久的變化
SMOOTH = 5                  # 曲線圖用的平滑幀數（AUC 與分布圖用未平滑的機率）
os.makedirs(OUT_DIR, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

d = pd.read_csv(os.path.join(DATA_DIR, "video_features.csv"), encoding="utf-8-sig")
d["vid"] = d["scene"] + "_" + d["video"]
d = d.sort_values(["vid", "frame"]).reset_index(drop=True)

# 時間特徵：與 0.5 秒前相比的軀幹角度、髖部高度變化（以時間回看，不受偵測缺幀影響）
parts = []
for _, g in d.groupby("vid", sort=False):
    g = g.copy(); t = g["t"].values
    idx = np.searchsorted(t, t - LOOKBACK_SEC, side="left")
    g["d_angle"] = g["torso_angle"].values - g["torso_angle"].values[idx]
    g["d_hip"] = g["hip_y"].values - g["hip_y"].values[idx]
    parts.append(g)
d = pd.concat(parts).reset_index(drop=True)

STATIC = ["torso_angle", "aspect", "hip_y"]
TEMPORAL = STATIC + ["d_angle", "d_hip"]

def oof_proba(feats):
    """每一幀的機率都來自『沒看過該影片』的模型"""
    p = np.zeros(len(d))
    for tr, te in GroupKFold(5).split(d, groups=d["vid"]):
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        m.fit(d.loc[tr, feats], d.loc[tr, "is_fall"])
        p[te] = m.predict_proba(d.loc[te, feats])[:, 1]
    return p

d["p_static"] = oof_proba(STATIC)
d["p_temporal"] = oof_proba(TEMPORAL)
d["p_smooth"] = d.groupby("vid")["p_temporal"].transform(lambda s: s.rolling(SMOOTH, min_periods=1).mean())

print(f"AUC 只用當前姿勢   = {roc_auc_score(d.is_fall, d.p_static):.3f}")
print(f"AUC 加入時間變化   = {roc_auc_score(d.is_fall, d.p_temporal):.3f}")
for sc, g in d.groupby("scene"):
    print(f"   {sc}: AUC={roc_auc_score(g.is_fall, g.p_temporal):.3f}")
for col, nm in [("p_static", "只用當前姿勢"), ("p_temporal", "加入時間變化")]:
    tn, fp, fn, tp = confusion_matrix(d.is_fall, d[col] >= .5).ravel()
    print(f"門檻0.5 {nm}: 抓到跌倒畫面 {tp}/{tp+fn}, 誤報 {fp}/{tn+fp}, precision={tp/(tp+fp):.2f}, recall={tp/(tp+fn):.2f}")
d.to_csv(os.path.join(OUT_DIR, "video_frame_probabilities.csv"), index=False, encoding="utf-8-sig")
