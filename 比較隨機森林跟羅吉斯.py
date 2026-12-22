import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score

def rep(name, y, p):
    pr = (p >= .5).astype(int)
    print(f"  {name:<20} AUC {roc_auc_score(y,p):.3f}  P {precision_score(y,pr):.3f}  R {recall_score(y,pr):.3f}  F1 {f1_score(y,pr):.3f}")

models = {
 "Logistic Regression": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
 "Random Forest": lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=0, n_jobs=-1)),
}
# ---- A. frame level (same as 影片模型.py)
d = pd.read_csv("video_features.csv", encoding="utf-8-sig")
d["vid"] = d["scene"] + "_" + d["video"]
d = d.sort_values(["vid","frame"]).reset_index(drop=True)
parts=[]
for _, g in d.groupby("vid", sort=False):
    g=g.copy(); t=g["t"].values; idx=np.searchsorted(t, t-0.5, side="left")
    g["d_angle"]=g["torso_angle"].values-g["torso_angle"].values[idx]; g["d_hip"]=g["hip_y"].values-g["hip_y"].values[idx]; parts.append(g)
d=pd.concat(parts).reset_index(drop=True)
feats=["torso_angle","aspect","hip_y","d_angle","d_hip"]
print("A. frame level, 5-fold by video, features =", feats)
for name,mk in models.items():
    p=np.zeros(len(d))
    for tr,te in GroupKFold(5).split(d,groups=d["vid"]):
        m=mk(); m.fit(d.loc[tr,feats], d.loc[tr,"is_fall"]); p[te]=m.predict_proba(d.loc[te,feats])[:,1]
    rep(name, d.is_fall.values, p)
# ---- B. 16-point windows (same as RNN.py)
df = pd.read_csv("video_features.csv").sort_values(["scene","video","frame"])
df["vid"]=df.scene+"/"+df.video; df["aspect"]=df.aspect.clip(0,5)/5; df["torso_angle"]=df.torso_angle/90
F=["hip_y","torso_angle","aspect"]; X=[];y=[];v=[]
for vid,g in df.groupby("vid"):
    a=g[F].values.astype("float32"); lab=g.is_fall.values
    for end in range(16,len(g)+1,2):
        X.append(a[end-16:end]); y.append(int(lab[end-16:end].max())); v.append(vid)
X=np.array(X); y=np.array(y); v=np.array(v)
Xf=np.concatenate([X[:,-1,:],X[:,-1,:]-X[:,0,:],X.max(axis=1),X.min(axis=1)],axis=1)
print("B. 16-point windows (", len(y), "), 5-fold by video, 12 summary features")
for name,mk in models.items():
    p=np.zeros(len(y))
    for tr,te in GroupKFold(5).split(Xf,y,v):
        m=mk(); m.fit(Xf[tr],y[tr]); p[te]=m.predict_proba(Xf[te])[:,1]
    rep(name,y,p)