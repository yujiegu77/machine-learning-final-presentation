"""
對齊跌倒起點的軀幹角度、寬高比曲線（簡報「影片資料」頁的圖）
做法：每支有跌倒的影片，以標註的跌倒起點為時間 0；每 0.25 秒一格，取所有影片的中位數（實線），
      陰影為四分位距（Q1～Q3，大部分影片落在的範圍）。
使用：與 video_features.csv 放同一資料夾，執行  python plot_fall_aligned.py
需要：pandas numpy matplotlib
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR, OUT = ".", "fall_aligned_curves.png"
BIN, T_MIN, T_MAX = 0.25, -2.0, 3.0         # 每格 0.25 秒；畫 -2 ～ +3 秒

d = pd.read_csv(os.path.join(DATA_DIR, "video_features.csv"), encoding="utf-8-sig")
d["vid"] = d["scene"] + "_" + d["video"]
t0 = d[d.is_fall == 1].groupby("vid")["t"].min().rename("t0")      # 每支影片的跌倒起點（秒）
f = d.join(t0, on="vid").dropna(subset=["t0"]).copy()               # 只留有跌倒的影片
f["bin"] = (((f["t"] - f["t0"]) / BIN).round() * BIN).round(3)      # 相對跌倒起點的時間，四捨五入到 0.25 秒
f = f[(f.bin >= T_MIN) & (f.bin <= T_MAX)]
print("有跌倒的影片數：", f.vid.nunique())

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, col, title in zip(axes, ["torso_angle", "aspect"], ["Torso angle (deg)", "Width / Height"]):
    g = f.groupby("bin")[col]
    med, q1, q3 = g.median(), g.quantile(.25), g.quantile(.75)
    ax.fill_between(med.index, q1, q3, color="#1A9E8F", alpha=.3, lw=0)
    ax.plot(med.index, med.values, color="#1A9E8F", lw=2)
    ax.axvline(0, color="#d62728", ls="--", lw=1.2, alpha=.85)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title); ax.set_xlabel("Time from annotated fall start (s)"); ax.set_xlim(T_MIN, T_MAX)
plt.tight_layout(); plt.savefig(OUT, dpi=150)
print("已輸出", os.path.abspath(OUT))