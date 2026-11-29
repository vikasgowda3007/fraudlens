"""Post-deficiency checks (Group 6 response): pre-transaction model, rule baseline on the test window,
and served-model parity. Run: python experiments/exp_realtime_and_parity.py"""
import json

import pandas as pd

from fraudlens.data.paysim import generate_synthetic
from fraudlens.features.engineering import POST_TRANSACTION, build_features
from fraudlens.models.train import LEAKY, run, temporal_split

df = generate_synthetic(30000, seed=42)
X, y = build_features(df), df.isFraud
_, _, Xte, _, _, yte = temporal_split(df, X, y)
rule = df.loc[Xte.index, "isFlaggedFraud"].to_numpy()
tp = int((rule & yte.to_numpy()).sum())
print(f"Rule on test window: flagged={rule.sum()} caught={tp}/{int(yte.sum())} "
      f"recall={tp / yte.sum():.3f} precision={tp / max(rule.sum(), 1):.3f}")

rows = []
for s in range(5):
    d = generate_synthetic(30000, seed=s)
    for name, drop in [("full", None), ("realtime_pre_tx", POST_TRANSACTION), ("no_balance", LEAKY)]:
        r = run(d, seed=s, drop_features=drop)
        for model in ("xgboost_only", "blended"):
            m = r[model]
            rows.append(dict(seed=s, features=name, model=model, pr_auc=m["pr_auc"], f1=m["f1"],
                             precision=m["precision"], recall=m["recall"]))
t = pd.DataFrame(rows)
print("Seed 42 (report configuration):")
for name, drop in [("full", None), ("realtime_pre_tx", POST_TRANSACTION), ("no_balance", LEAKY)]:
    r = run(df, seed=42, drop_features=drop)
    print(name, json.dumps({k: {m: round(r[k][m], 3) for m in ("pr_auc", "f1", "precision", "recall")}
                            for k in ("xgboost_only", "blended")}))
print("\nFive seeds (mean ± sd):")
g = t.groupby(["features", "model"])[["pr_auc", "f1", "precision", "recall"]].agg(["mean", "std"]).round(3)
print(g.to_string())
