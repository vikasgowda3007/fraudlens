"""Reproduces Figures for Section 5 from the FraudLens repo (synthetic data, n=30000). Run from the repo root with the repo venv."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score
from fraudlens.data.paysim import generate_synthetic
from fraudlens.features.engineering import build_features, FEATURE_NAMES
from fraudlens.models.train import temporal_split, run, LEAKY
from fraudlens.models.detector import FraudDetector
from fraudlens.evaluation.metrics import best_f1_threshold
from fraudlens.xai.shap_explainer import ShapExplainer
import sys; out = sys.argv[1] if len(sys.argv) > 1 else "."
plt.rcParams.update({"font.size": 11, "figure.dpi": 200})
df = generate_synthetic(30000); X, y = build_features(df), df.isFraud
Xtr, Xva, Xte, ytr, yva, yte = temporal_split(df, X, y)
det = FraudDetector().fit(Xtr, ytr)
# Fig A: PR curves
fig, ax = plt.subplots(figsize=(6, 4.2))
for name, s in [("XGBoost only", det.fraud_proba(Xte)), ("Blended (0.8 XGB + 0.2 IF)", det.score(Xte)), ("IsolationForest only", det.anomaly_score(Xte))]:
    p, r, _ = precision_recall_curve(yte, s); ax.plot(r, p, label=f"{name} (AP={average_precision_score(yte, s):.3f})")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-recall curves, temporal test split (n=9,000; 88 fraud)"); ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(f"{out}/fig_pr_curves.png"); plt.close(fig)
# Fig B: ablation over 5 seeds
full, abl = [], []
for s in range(5):
    d = generate_synthetic(30000, seed=s)
    full.append(run(d, seed=s)["xgboost_only"]["pr_auc"]); abl.append(run(d, seed=s, drop_features=LEAKY)["xgboost_only"]["pr_auc"])
fig, ax = plt.subplots(figsize=(6, 4.2)); w = .38; xs = np.arange(5)
ax.bar(xs - w/2, full, w, label="All 19 features"); ax.bar(xs + w/2, abl, w, label="Balance/drain features removed")
ax.set_xticks(xs); ax.set_xticklabels([f"seed {i}" for i in range(5)]); ax.set_ylabel("PR-AUC (average precision)"); ax.set_ylim(0, 1.05)
ax.set_title(f"Ablation: mean {np.mean(full):.3f} vs {np.mean(abl):.3f}"); ax.legend(fontsize=8, loc="lower right"); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(f"{out}/fig_ablation.png"); plt.close(fig)
# Fig C: SHAP drivers for a flagged test transaction
det.threshold = best_f1_threshold(yva, det.score(Xva)); sh = ShapExplainer(det)
i = int(np.where((det.score(Xte) >= det.threshold) & (yte.to_numpy() == 1))[0][0])
c = sh.explain(Xte.iloc[[i]], top_k=6)[0][::-1]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.barh([f"{k.feature} = {k.value:.4g}" for k in c], [k.shap for k in c], color=["#c0392b" if k.shap > 0 else "#2471a3" for k in c])
ax.axvline(0, color="k", lw=.8); ax.set_xlabel("SHAP contribution (log-odds; red raises risk)"); ax.set_title(f"Top drivers, flagged true-fraud test transaction (score {det.score(Xte.iloc[[i]])[0]:.3f})", fontsize=9)
fig.tight_layout(); fig.savefig(f"{out}/fig_shap_example.png"); plt.close(fig)
print("full", np.round(full, 3), "abl", np.round(abl, 3))
