"""Scoring service: ties detector, SHAP, privacy boundary, LLM rationale, phishing signal, audit log."""
from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from pathlib import Path

import pandas as pd

from fraudlens.data.paysim import generate_synthetic
from fraudlens.features.anonymize import anonymize_frame, deidentified_summary
from fraudlens.features.engineering import build_features
from fraudlens.llm.rationale import LLMClient, build_packet, generate_rationale
from fraudlens.models.detector import FraudDetector
from fraudlens.models.train import temporal_split
from fraudlens.evaluation.metrics import best_f1_threshold
from fraudlens.phishing.classifier import PhishingClassifier, generate_messages
from fraudlens.xai.shap_explainer import ShapExplainer

PHISH_ALERT = 0.7


class FraudService:
    def __init__(self, db_path: str = ":memory:", llm: LLMClient | None = None,
                 secret: bytes | None = None, n_train: int = 30000, model_path: str | None = None):
        self.secret = secret or os.environ.get("FRAUDLENS_SECRET", "dev-only-secret").encode()
        self.llm = llm
        model_path = model_path or os.environ.get("FRAUDLENS_MODEL")
        if model_path:  # serve exactly the evaluated artifact (python -m fraudlens.models.train --out artifacts)
            self.detector = FraudDetector.load(model_path)
            self.model_source = f"artifact:{Path(model_path).name}"
        else:  # same corpus and seed as the reported experiments (30,000 rows, seed 42)
            df = generate_synthetic(n_train, seed=42)
            X, y = build_features(df), df.isFraud
            Xtr, Xva, _, ytr, yva, _ = temporal_split(df, X, y)
            self.detector = FraudDetector().fit(Xtr, ytr)
            self.detector.threshold = best_f1_threshold(yva, self.detector.score(Xva))
            self.model_source = f"trained_at_startup:n={n_train},seed=42"
        self.explainer = ShapExplainer(self.detector)
        msgs = generate_messages()
        self.phishing = PhishingClassifier().fit(msgs.text, msgs.is_phishing)
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.db.execute("""CREATE TABLE IF NOT EXISTS alerts(
            id TEXT PRIMARY KEY, ts REAL, score REAL, flagged INTEGER, phishing_score REAL,
            payload TEXT, feedback TEXT)""")
        # Append-only audit trail: one row per analyst verdict, never updated or deleted.
        self.db.execute("""CREATE TABLE IF NOT EXISTS feedback_events(
            seq INTEGER PRIMARY KEY AUTOINCREMENT, alert_id TEXT NOT NULL, verdict TEXT NOT NULL,
            reviewer TEXT NOT NULL, ts REAL NOT NULL)""")
        self.db.execute("""CREATE TRIGGER IF NOT EXISTS feedback_events_no_update BEFORE UPDATE ON feedback_events
            BEGIN SELECT RAISE(ABORT, 'feedback_events is append-only'); END""")
        self.db.execute("""CREATE TRIGGER IF NOT EXISTS feedback_events_no_delete BEFORE DELETE ON feedback_events
            BEGIN SELECT RAISE(ABORT, 'feedback_events is append-only'); END""")

    def score_transaction(self, tx: dict, message: str | None = None) -> dict:
        t0 = time.perf_counter()
        raw = pd.DataFrame([tx])
        X = build_features(raw)
        parts = {k: float(v[0]) for k, v in self.detector.components(X).items()}
        score = parts["xgboost_weighted"] + parts["anomaly_weighted"]
        phish = float(self.phishing.score([message])[0]) if message else None
        # phishing context nudges triage priority only; it never overrides the detector
        flagged = score >= self.detector.threshold
        contribs = self.explainer.explain(X, top_k=4)[0]
        anon = anonymize_frame(raw, self.secret).iloc[0]
        packet = build_packet(score, deidentified_summary(anon), contribs)
        rationale = generate_rationale(packet, self.llm)
        result = {
            "alert_id": uuid.uuid4().hex[:12], "risk_score": round(score, 4), "flagged": bool(flagged),
            "risk_band": packet.risk_band, "phishing_score": None if phish is None else round(phish, 3),
            "phishing_context": bool(phish is not None and phish >= PHISH_ALERT),
            "score_components": {k: round(v, 4) for k, v in parts.items()},
            # SHAP explains the XGBoost component only (log-odds scale), not the anomaly part.
            "drivers_explain": "xgboost_component_log_odds",
            "drivers": [{"feature": c.feature, "shap": round(c.shap, 3), "direction": c.direction} for c in contribs],
            "model_source": self.model_source,
            "rationale": rationale.text, "rationale_source": rationale.source,
            "account_pseudonym": anon["nameOrig"],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
        self.db.execute("INSERT INTO alerts VALUES (?,?,?,?,?,?,NULL)",
                        (result["alert_id"], time.time(), score, int(flagged), phish, json.dumps(result)))
        self.db.commit()
        return result

    def list_alerts(self, flagged_only: bool = True, limit: int = 50) -> list[dict]:
        q = "SELECT payload, feedback FROM alerts " + ("WHERE flagged=1 " if flagged_only else "") + "ORDER BY ts DESC LIMIT ?"
        return [{**json.loads(p), "feedback": f} for p, f in self.db.execute(q, (limit,))]

    def add_feedback(self, alert_id: str, verdict: str, reviewer: str = "analyst") -> bool:
        if self.db.execute("SELECT 1 FROM alerts WHERE id=?", (alert_id,)).fetchone() is None:
            return False
        self.db.execute("INSERT INTO feedback_events(alert_id, verdict, reviewer, ts) VALUES (?,?,?,?)",
                        (alert_id, verdict, reviewer, time.time()))
        self.db.execute("UPDATE alerts SET feedback=? WHERE id=?", (verdict, alert_id))  # latest, for display
        self.db.commit()
        return True

    def feedback_history(self, alert_id: str) -> list[dict]:
        q = "SELECT seq, verdict, reviewer, ts FROM feedback_events WHERE alert_id=? ORDER BY seq"
        return [{"seq": a, "verdict": v, "reviewer": r, "ts": t} for a, v, r, t in self.db.execute(q, (alert_id,))]
