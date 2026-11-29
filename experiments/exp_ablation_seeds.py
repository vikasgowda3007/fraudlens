import json, numpy as np, pandas as pd
from fraudlens.data.paysim import generate_synthetic
from fraudlens.models.train import run, ablation, LEAKY
from fraudlens.features.engineering import build_features, FEATURE_NAMES
df = generate_synthetic(30000)
print("DATA n=%d fraud=%d (%.2f%%)" % (len(df), df.isFraud.sum(), 100*df.isFraud.mean()))
print(df[df.isFraud==1].type.value_counts().to_dict(), "| legit types:", df[df.isFraud==0].type.value_counts().to_dict())
fl = df.isFlaggedFraud
print("isFlaggedFraud rule: flagged=%d, caught fraud=%d / %d" % (fl.sum(), ((fl==1)&(df.isFraud==1)).sum(), df.isFraud.sum()))
print("ABLATION (seed 42):", json.dumps(ablation(df), indent=1))
rows=[]
for s in range(5):
    d = generate_synthetic(30000, seed=s)
    f = run(d, seed=s)["xgboost_only"]; a = run(d, seed=s, drop_features=LEAKY)["xgboost_only"]
    rows.append((s, f["pr_auc"], f["f1"], a["pr_auc"], a["f1"], a["recall"], a["precision"]))
r = pd.DataFrame(rows, columns=["seed","full_prauc","full_f1","abl_prauc","abl_f1","abl_recall","abl_prec"])
print(r.round(3).to_string(index=False)); print(r.drop(columns="seed").agg(["mean","std"]).round(3).to_string())
