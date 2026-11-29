import numpy as np, pandas as pd, json, time, warnings; warnings.filterwarnings("ignore")
from scipy.special import expit
from fraudlens.data.paysim import generate_synthetic
from fraudlens.features.engineering import build_features, FEATURE_NAMES
from fraudlens.models.train import temporal_split
from fraudlens.models.detector import FraudDetector
from fraudlens.evaluation.metrics import best_f1_threshold
from fraudlens.xai.shap_explainer import ShapExplainer
from fraudlens.xai.lime_explainer import LimeExplainer, topk_overlap
from fraudlens.phishing.classifier import PhishingClassifier, generate_messages
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
df = generate_synthetic(30000); X,y = build_features(df), df.isFraud
Xtr,Xva,Xte,ytr,yva,yte = temporal_split(df,X,y)
det = FraudDetector().fit(Xtr,ytr); det.threshold = best_f1_threshold(yva, det.score(Xva))
sh = ShapExplainer(det)
# additivity
vals = np.asarray(sh._explainer.shap_values(Xte[FEATURE_NAMES])); base = sh.base_value()
p = det.fraud_proba(Xte); recon = expit(base + vals.sum(1))
print("SHAP additivity max|expit(base+sum)-p| =", float(np.abs(recon-p).max()))
# SHAP vs LIME overlap on flagged test transactions
flag = np.where(det.score(Xte)>=det.threshold)[0][:25]
lm = LimeExplainer(det, Xtr.sample(2000, random_state=0))
ov=[]; t0=time.time()
for i in flag:
    s=[c.feature for c in sh.explain(Xte.iloc[[i]], top_k=5)[0]]
    l=[f for f,_ in lm.explain(Xte.iloc[[i]], top_k=5, num_samples=1000)]
    ov.append(topk_overlap(s,[x for x in l]))
print("LIME features sample:", l[:5])
print(f"SHAP-LIME top-5 overlap over {len(flag)} flagged: mean={np.mean(ov):.2f} min={min(ov):.2f} max={max(ov):.2f}")
t0=time.time(); sh.explain(Xte.iloc[[0]]); print("SHAP single-row ms:", round((time.time()-t0)*1000,1))
t0=time.time(); lm.explain(Xte.iloc[[0]], top_k=5, num_samples=1000); print("LIME single-row ms:", round((time.time()-t0)*1000,1))
# phishing track
m = generate_messages(); tr,te = train_test_split(m, test_size=0.3, random_state=0, stratify=m.is_phishing)
pc = PhishingClassifier().fit(tr.text,tr.is_phishing); pr = pc.score(te.text)
print("PHISH held-out (template corpus): acc=%.3f f1=%.3f n_test=%d unique_texts=%d/%d" % (accuracy_score(te.is_phishing,pr>=.5), f1_score(te.is_phishing,pr>=.5), len(te), m.text.nunique(), len(m)))
# end-to-end demo via service
from fraudlens.api.service import FraudService
svc = FraudService(n_train=20000)
cases = {
 "A_drain_transfer_night_with_phish": (dict(step=24*5+3,type="TRANSFER",amount=250000.0,nameOrig="C123456789",oldbalanceOrg=250000.0,newbalanceOrig=0.0,nameDest="C987654321",oldbalanceDest=0.0,newbalanceDest=0.0),"URGENT: your Chase account is locked. Verify your password at http://secure-login.example-verify.com within 24 hours"),
 "B_normal_payment": (dict(step=24*5+14,type="PAYMENT",amount=1200.0,nameOrig="C111222333",oldbalanceOrg=20000.0,newbalanceOrig=18800.0,nameDest="M555666777",oldbalanceDest=0.0,newbalanceDest=0.0),None),
 "C_legit_full_balance_cashout": (dict(step=24*9+11,type="CASH_OUT",amount=8000.0,nameOrig="C444555666",oldbalanceOrg=8000.0,newbalanceOrig=0.0,nameDest="C777888999",oldbalanceDest=40000.0,newbalanceDest=48000.0),None),
}
for k,(tx,msg) in cases.items():
    r = svc.score_transaction(tx,msg)
    print(k, json.dumps({a:r[a] for a in ["risk_score","flagged","risk_band","phishing_score","phishing_context","rationale_source","latency_ms"]}), "\n   drivers:", [(d['feature'],d['shap']) for d in r['drivers']], "\n   rationale:", r['rationale'])
print("service threshold:", svc.detector.threshold)
