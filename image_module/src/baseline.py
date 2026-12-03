import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sub = pd.read_csv("data/subset.csv")
feat = pd.read_csv("data/features_basic.csv")
df = sub.merge(feat, on="video_id")
cols = [c for c in feat.columns if c != "video_id"]

print(df.groupby("final_label")[cols].mean().round(3).T)

tr, te = df[df.split == "train"], df[df.split == "test"]
models = {
    "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "rf": RandomForestClassifier(n_estimators=300, random_state=0),
}
for name, model in models.items():
    model.fit(tr[cols], tr.final_label)
    p = model.predict_proba(te[cols])[:, 1]
    print(name, "AUC", round(roc_auc_score(te.final_label, p), 3),
          "F1", round(f1_score(te.final_label, p > 0.5), 3))