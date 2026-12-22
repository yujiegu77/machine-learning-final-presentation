import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score

T = 16          # 每個時間窗 16 個取樣點（每點相隔 2 幀，約 1.3 秒）
EPOCHS = 15
torch.manual_seed(0); np.random.seed(0)

df = pd.read_csv("video_features.csv").sort_values(["scene", "video", "frame"])
df["vid"] = df.scene + "/" + df.video
df["aspect"] = df.aspect.clip(0, 5) / 5
df["torso_angle"] = df.torso_angle / 90
feats = ["hip_y", "torso_angle", "aspect"]

X, y, vids, frames = [], [], [], []
for vid, g in df.groupby("vid"):
    a, lab, fr = g[feats].values.astype("float32"), g.is_fall.values, g.frame.values
    for end in range(T, len(g) + 1, 2):
        X.append(a[end - T:end])
        y.append(int(lab[end - T:end].max()))   # 這個時間窗內是否出現跌倒
        vids.append(vid); frames.append(fr[end - 1])
X, y, vids, frames = np.array(X), np.array(y, dtype="float32"), np.array(vids), np.array(frames)
print("時間窗數量", len(X), "跌倒比例", y.mean().round(3))

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.LSTM(len(feats), 32, batch_first=True)
        self.fc = nn.Linear(32, 1)
    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1]).squeeze(1)    # 用最後一個時間點輸出機率

prob = np.zeros(len(X))
for k, (tr, te) in enumerate(GroupKFold(5).split(X, y, vids)):   # 以影片為單位切分
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    pw = torch.tensor((1 - y[tr].mean()) / y[tr].mean())
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    Xtr, ytr = torch.tensor(X[tr]), torch.tensor(y[tr])
    for ep in range(EPOCHS):
        perm = torch.randperm(len(tr))
        for i in range(0, len(tr), 128):
            idx = perm[i:i + 128]
            opt.zero_grad()
            lossf(net(Xtr[idx]), ytr[idx]).backward()
            opt.step()
    with torch.no_grad():
        prob[te] = torch.sigmoid(net(torch.tensor(X[te]))).numpy()
    print("fold", k + 1, "完成", flush=True)

pred = (prob >= 0.5).astype(int)
print("LSTM  AUC %.3f  P %.3f  R %.3f  F1 %.3f" % (
    roc_auc_score(y, prob), precision_score(y, pred), recall_score(y, pred), f1_score(y, pred)))
out = pd.DataFrame({"vid": vids, "frame": frames, "y": y.astype(int), "prob_lstm": prob})
out.to_csv("window_probs_lstm.csv", index=False, encoding="utf-8-sig")
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

yi = y.astype(int)
Xf = np.concatenate([X[:, -1, :], X[:, -1, :] - X[:, 0, :], X.max(axis=1), X.min(axis=1)], axis=1)
m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
p = cross_val_predict(m, Xf, yi, groups=vids, cv=GroupKFold(5), method="predict_proba")[:, 1]
pr = (p >= 0.5).astype(int)
print("Logistic(同標籤) AUC %.3f  P %.3f  R %.3f  F1 %.3f" % (
    roc_auc_score(yi, p), precision_score(yi, pr), recall_score(yi, pr), f1_score(yi, pr)))
# 畫一支影片的「跌倒機率」隨時間變化
v = df[df.is_fall == 1].vid.iloc[0]
m = vids == v
fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(frames[m] / 25, prob[m], lw=2)
ff = df[(df.vid == v) & (df.is_fall == 1)].frame
ax.axvspan(ff.min() / 25, ff.max() / 25, color="red", alpha=0.2, label="Fall (annotated)")
ax.set_ylim(0, 1); ax.set_xlabel("Time (s)"); ax.set_ylabel("Fall probability"); ax.set_title(v); ax.legend()
plt.tight_layout(); plt.savefig("rnn_prob.png", dpi=200); plt.show()