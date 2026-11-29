import warnings, time, json, collections; warnings.filterwarnings("ignore")
import numpy as np
from fraudlens.data.paysim import generate_synthetic
from fraudlens.features.engineering import build_features
from fraudlens.models.train import temporal_split
from fraudlens.models.detector import FraudDetector
from fraudlens.evaluation.metrics import best_f1_threshold
from fraudlens.xai.shap_explainer import ShapExplainer
from fraudlens.features.anonymize import anonymize_frame, deidentified_summary
from fraudlens.llm.rationale import (build_packet, HFLocalClient, SYSTEM_PROMPT, privacy_scan, guard_output, TemplateClient, generate_rationale)
df = generate_synthetic(30000); X,y = build_features(df), df.isFraud
Xtr,Xva,Xte,ytr,yva,yte = temporal_split(df,X,y)
det = FraudDetector().fit(Xtr,ytr); det.threshold = best_f1_threshold(yva, det.score(Xva)); sh = ShapExplainer(det)
idx = np.where(det.score(Xte)>=det.threshold)[0][:30]
raw = df.loc[Xte.index[idx]]
t0=time.time(); client = HFLocalClient(); print("model load s:", round(time.time()-t0,1))
res=collections.Counter(); lat=[]; examples=[]
for pos,i in enumerate(idx):
    row = raw.iloc[[pos]]
    contribs = sh.explain(Xte.iloc[[i]], top_k=4)[0]
    anon = anonymize_frame(row, b"k").iloc[0]
    pkt = build_packet(float(det.score(Xte.iloc[[i]])[0]), deidentified_summary(anon), contribs)
    privacy_scan(SYSTEM_PROMPT+pkt.to_json())
    t=time.perf_counter(); txt = client.generate(SYSTEM_PROMPT, pkt.to_json()).strip(); lat.append(time.perf_counter()-t)
    ok = guard_output(txt, pkt); res["guard_pass" if ok else "guard_reject"]+=1
    r = generate_rationale(pkt, client); res["final_source_"+r.source]+=1
    if len(examples)<3: examples.append((ok, txt))
print(dict(res)); print("llm latency s mean/p95:", round(np.mean(lat),2), round(np.percentile(lat,95),2), "n=",len(lat))
for ok,t in examples: print("GUARD_PASS" if ok else "GUARD_REJECT", "|", t[:400].replace("\n"," "))
