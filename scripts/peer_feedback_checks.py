"""Supplementary checks prompted by peer feedback (Group 30, Milestone 6). Post-hoc; no tuning; test set NOT used.

    python scripts/peer_feedback_checks.py

A. Proxy check: can the personal attributes be recovered from the features that stay in the model, and do group
   gaps in Dropout recall change when personal attributes are removed?
B. Resampling: random over- and under-sampling (inside each training fold) versus class weighting.
Data: train + validation rows (3,760 students), 5-fold x 3-repeat stratified CV (seed 42), early features, selected settings.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.data import load_data, make_splits, feature_sets, file_md5
from src.experiments import pipeline
from src.models import make_pipeline

cfg = json.loads((ROOT / "configs" / "baseline.json").read_text()); assert file_md5() == cfg["dataset_md5"]
best = json.loads((ROOT / "results" / "m5_best_params.json").read_text())
df = load_data(); Xtr, Xva, Xte, ytr, yva, yte = make_splits(df); fs = feature_sets(df)
X = pd.concat([Xtr, Xva]); y = pd.concat([ytr, yva]); cols = fs["early"]; CL = ["Dropout", "Enrolled", "Graduate"]; t0 = time.time()
R = ROOT / "results"; SEED = 42
PERSONAL = ["Gender", "Age at enrollment", "Marital status", "Nacionality", "International", "Displaced", "Educational special needs"]
FIN = ["Debtor", "Tuition fees up to date", "Scholarship holder"]
def log(*a): print(f"[{time.time()-t0:4.0f}s]", *a, flush=True)

# ---- A1: how strongly do the financial variables relate to the personal attributes? ----------------------------------
targets = {"Gender (male)": (X["Gender"] == 1).astype(int), "International": X["International"], "Age >= 25": (X["Age at enrollment"] >= 25).astype(int)}
rows = []
for tname, t in targets.items():
    for f in FIN:
        rows.append({"check": "phi correlation", "target": tname, "predictor": f, "value": float(np.corrcoef(X[f], t)[0, 1])})
# ---- A2: can each personal attribute be predicted from the features that remain after removing ALL personal attributes? -----
rest = [c for c in cols if c not in PERSONAL]
cv5 = StratifiedKFold(5, shuffle=True, random_state=SEED)
for tname, t in targets.items():
    for label, feats in [("financial variables only", FIN), ("all remaining features", rest)]:
        p = cross_val_predict(make_pipeline(feats, LogisticRegression(max_iter=3000)), X[feats], t, cv=cv5, method="predict_proba")[:, 1]
        rows.append({"check": "ROC-AUC predicting attribute", "target": tname, "predictor": label, "value": roc_auc_score(t, p)})
pd.DataFrame(rows).round(4).to_csv(R / "peer_proxy_check.csv", index=False); log("proxy done")

# ---- A3: group gaps in Dropout recall with vs without personal attributes (selected model, out-of-fold) -------------------
gaps = []
groups = {"Female": X["Gender"] == 0, "Male": X["Gender"] == 1, "Age < 25": X["Age at enrollment"] < 25, "Age >= 25": X["Age at enrollment"] >= 25}
for mname in ["hgb", "logreg"]:
    for label, feats in [("with personal attributes", cols), ("without personal attributes", rest)]:
        est = pipeline(mname, feats, SEED, **best[f"early|{mname}"])
        pred = pd.Series(cross_val_predict(est, X[feats], y, cv=cv5), index=X.index)
        rec = {g: recall_score(y[m], pred[m], labels=["Dropout"], average=None, zero_division=0)[0] for g, m in groups.items()}
        gaps.append({"model": mname, "features": label, "macro_F1": f1_score(y, pred, average="macro"), "recall_female": rec["Female"], "recall_male": rec["Male"],
                     "gap_male_minus_female": rec["Male"] - rec["Female"], "recall_age_lt25": rec["Age < 25"], "recall_age_ge25": rec["Age >= 25"], "gap_ge25_minus_lt25": rec["Age >= 25"] - rec["Age < 25"]})
    log("gaps", mname)
pd.DataFrame(gaps).round(4).to_csv(R / "peer_group_gaps.csv", index=False)

# ---- B: resampling inside each training fold ---------------------------------------------------------------------------------
rng = np.random.default_rng(SEED)
def resample(Xf, yf, mode):
    if mode == "none": return Xf, yf
    counts = yf.value_counts(); n_target = counts.max() if mode == "over" else counts.min(); idx = []
    for c in CL:
        ci = np.flatnonzero(yf.to_numpy() == c); idx.append(rng.choice(ci, size=n_target, replace=(mode == "over" or len(ci) < n_target)))
    idx = np.concatenate(idx); return Xf.iloc[idx], yf.iloc[idx]
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED); res = []
variants = [("no weights, no resampling", "none", None), ("class weights (current choice)", "none", "balanced"), ("random oversampling", "over", None), ("random undersampling", "under", None)]
for mname in ["logreg", "hgb"]:
    for label, mode, cw in variants:
        f1s, recs = [], []
        for tr, va in rcv.split(X[cols], y):
            Xf, yf = resample(X[cols].iloc[tr], y.iloc[tr], mode)
            est = pipeline(mname, cols, SEED, **{**best[f"early|{mname}"], "class_weight": cw}).fit(Xf, yf); p = est.predict(X[cols].iloc[va])
            f1s.append(f1_score(y.iloc[va], p, average="macro")); recs.append(recall_score(y.iloc[va], p, labels=CL, average=None))
        recs = np.array(recs)
        res.append({"model": mname, "variant": label, "macro_F1_mean": np.mean(f1s), "macro_F1_sd": np.std(f1s), "recall_Dropout": recs[:, 0].mean(), "recall_Enrolled": recs[:, 1].mean(), "recall_Graduate": recs[:, 2].mean()})
        log("resampling", mname, label, round(np.mean(f1s), 4))
pd.DataFrame(res).round(4).to_csv(R / "peer_resampling.csv", index=False); log("DONE")
