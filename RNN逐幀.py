"""
RNN（LSTM）逐幀判斷跌倒：每個畫面用「它自己＋前面 15 個時間點」共 16 點（約 1.3 秒）預測，
標籤是「這一個畫面是不是跌倒」（is_fall），與 Logistic / Random Forest 的逐幀設定一致，可直接比較。
評估：以影片為單位的 5 折交叉驗證。

使用：把本檔和 video_features.csv 放同一資料夾，執行  python rnn_framewise.py
需要：pip install tensorflow pandas numpy scikit-learn matplotlib
"""
import os, random
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score

# ===================== 設定 =====================
DATA_DIR, OUT_DIR = ".", "output_rnn"
FEATS = ["torso_angle", "aspect", "hip_y"]   # 每個時間點的輸入（LSTM 會自己學變化量）
WINDOW = 16                                   # 16 個時間點，約 1.3 秒
EPOCHS, BATCH, UNITS = 15, 128, 32
THRESHOLD = 0.5
SEED = 0
# ================================================
os.makedirs(OUT_DIR, exist_ok=True)
random.seed(SEED); np.random.seed(SEED); tf.keras.utils.set_random_seed(SEED)
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

d = pd.read_csv(os.path.join(DATA_DIR, "video_features.csv"), encoding="utf-8-sig")
d["vid"] = d["scene"] + "_" + d["video"]
d = d.sort_values(["vid", "frame"]).reset_index(drop=True)

# ---- 建立「每個畫面一個時間窗」：影片開頭不足 16 點時，用第一個畫面往前補 ----
X, y, groups, rows = [], [], [], []
for v, g in d.groupby("vid", sort=False):
    f = g[FEATS].values.astype("float32")
    pad = np.vstack([np.repeat(f[:1], WINDOW - 1, axis=0), f])
    for i in range(len(f)):
        X.append(pad[i:i + WINDOW])                  # 第 i 個畫面 + 前面 15 個點
    y += list(g["is_fall"].values); groups += [v] * len(g); rows += list(g.index)
X, y, groups = np.array(X), np.array(y), np.array(groups)
print("時間窗數量（＝畫面數）:", len(X), "| 跌倒畫面占比: %.1f%%" % (y.mean() * 100))

def build():
    m = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(WINDOW, len(FEATS))),
        tf.keras.layers.LSTM(UNITS),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid")])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    return m

# ---- 以影片為單位 5 折交叉驗證 ----
prob = np.zeros(len(X))
for k, (tr, te) in enumerate(GroupKFold(5).split(X, y, groups), 1):
    mu = X[tr].reshape(-1, len(FEATS)).mean(0); sd = X[tr].reshape(-1, len(FEATS)).std(0) + 1e-6   # 只用訓練折的統計量標準化
    Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
    n_pos = y[tr].sum(); n_neg = len(tr) - n_pos
    cw = {0: len(tr) / (2 * n_neg), 1: len(tr) / (2 * n_pos)}            # 類別不平衡：跌倒畫面權重較大（同 balanced）
    m = build(); m.fit(Xtr, y[tr], epochs=EPOCHS, batch_size=BATCH, class_weight=cw, verbose=0)
    prob[te] = m.predict(Xte, batch_size=512, verbose=0).ravel()
    print(f"  第 {k} 折完成：測試影片 {len(set(groups[te]))} 支，AUC={roc_auc_score(y[te], prob[te]):.3f}")

pred = prob >= THRESHOLD
print("\n===== RNN（LSTM）逐幀，5 折（以影片為單位）=====")
print(f"AUC={roc_auc_score(y, prob):.3f}  Precision={precision_score(y, pred):.3f}  "
      f"Recall={recall_score(y, pred):.3f}  F1={f1_score(y, pred):.3f}   （門檻 {THRESHOLD}）")
for sc in sorted(d["scene"].unique()):
    mk = d["scene"].values[rows] == sc
    print(f"   {sc}: AUC={roc_auc_score(y[mk], prob[mk]):.3f}")

out = d.loc[rows, ["scene", "video", "frame", "t", "is_fall"]].copy(); out["p_lstm"] = prob
out.to_csv(os.path.join(OUT_DIR, "video_frame_probabilities_lstm.csv"), index=False, encoding="utf-8-sig")

# ---- 機率分布圖（各類別換算成百分比）----
plt.figure(figsize=(5.5, 3.8))
for lab, nm, c in [(0, "非跌倒畫面", "#2a9d8f"), (1, "跌倒畫面", "#e76f6f")]:
    x = prob[y == lab]
    plt.hist(x, bins=10, range=(0, 1), weights=np.ones(len(x)) * 100 / len(x), alpha=.7, color=c, label=f"{nm} (n={len(x):,})")
plt.axvline(THRESHOLD, ls="--", c="k"); plt.xlabel("LSTM 預測跌倒機率"); plt.ylabel("該類畫面的百分比 (%)"); plt.legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "lstm_probability_hist.png"), dpi=150); plt.close()
print("完成，結果在", os.path.abspath(OUT_DIR))