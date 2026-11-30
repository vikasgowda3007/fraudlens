"""Regression tests for the deficiencies accepted in the Group 6 response (D2, D4, D6, D11, D12, D13)."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from fraudlens.data.paysim import generate_synthetic
from fraudlens.features.engineering import FEATURE_NAMES, POST_TRANSACTION, build_features
from fraudlens.llm.rationale import BANNED


def test_balance_residuals_zero_for_consistent_cash_in_and_debits():  # D12
    df = generate_synthetic(5000, seed=1)
    X = build_features(df)
    legit_in = (df.type == "CASH_IN") & (df.isFraud == 0)
    assert legit_in.sum() > 0
    assert np.allclose(X.loc[legit_in, "orig_balance_error"], 0.0)
    rows = pd.DataFrame([
        dict(step=1, type="CASH_IN", amount=100.0, nameOrig="C1", oldbalanceOrg=1000.0, newbalanceOrig=1100.0,
             nameDest="C2", oldbalanceDest=500.0, newbalanceDest=400.0, isFraud=0, isFlaggedFraud=0),
        dict(step=1, type="PAYMENT", amount=100.0, nameOrig="C1", oldbalanceOrg=1000.0, newbalanceOrig=900.0,
             nameDest="C2", oldbalanceDest=500.0, newbalanceDest=600.0, isFraud=0, isFlaggedFraud=0),
    ])
    f = build_features(rows)
    assert (f.orig_balance_error == 0).all() and (f.dest_balance_error == 0).all()


def test_post_transaction_fields_are_model_features():  # D2
    assert set(POST_TRANSACTION) <= set(FEATURE_NAMES)
    assert "oldbalanceOrg" not in POST_TRANSACTION and "amount" not in POST_TRANSACTION


@pytest.mark.parametrize("text", ["The account should be closed immediately.", "The account should be frozen immediately.",
                                  "The account must be blocked.", "Freeze the account.", "We recommend suspending the account."])
def test_guard_blocks_action_advice_any_order(text):  # D13
    assert BANNED.search(text)


@pytest.mark.parametrize("text", ["Flagged because the origin account was emptied late at night.",
                                  "The destination account was previously empty."])
def test_guard_allows_descriptive_text(text):
    assert not BANNED.search(text)


def test_feedback_history_is_append_only_and_score_components_sum():  # D11, D4, D6
    from fraudlens.api.service import FraudService
    svc = FraudService(n_train=6000)
    tx = {"step": 3, "type": "TRANSFER", "amount": 250000, "nameOrig": "C100000001", "oldbalanceOrg": 250000,
          "newbalanceOrig": 0, "nameDest": "C200000002", "oldbalanceDest": 0, "newbalanceDest": 0}
    r = svc.score_transaction(tx)
    c = r["score_components"]
    assert abs(c["xgboost_weighted"] + c["anomaly_weighted"] - r["risk_score"]) < 1e-3
    assert r["drivers_explain"] == "xgboost_component_log_odds" and r["model_source"].startswith("trained_at_startup")
    assert svc.add_feedback(r["alert_id"], "confirmed_fraud", "alice")
    assert svc.add_feedback(r["alert_id"], "false_positive", "bob")
    h = svc.feedback_history(r["alert_id"])
    assert [e["verdict"] for e in h] == ["confirmed_fraud", "false_positive"] and h[0]["reviewer"] == "alice"
    with pytest.raises(sqlite3.DatabaseError):
        svc.db.execute("UPDATE feedback_events SET verdict='x'")
    with pytest.raises(sqlite3.DatabaseError):
        svc.db.execute("DELETE FROM feedback_events")
    assert not svc.add_feedback("missing", "needs_review")


def test_service_serves_saved_artifact(tmp_path):  # D6
    from fraudlens.api.service import FraudService
    from fraudlens.models.train import run
    run(generate_synthetic(6000), out_dir=tmp_path)
    svc = FraudService(model_path=str(tmp_path / "detector.joblib"))
    assert svc.model_source == "artifact:detector.joblib"


def test_realtime_model_ignores_post_transaction_values():  # D2: served real-time artifact
    from fraudlens.models.train import run
    from fraudlens.models.detector import FraudDetector
    import tempfile, pathlib
    df = generate_synthetic(6000, seed=3)
    with tempfile.TemporaryDirectory() as d:
        run(df, out_dir=d, drop_features=POST_TRANSACTION)
        det = FraudDetector.load(pathlib.Path(d) / "detector.joblib")
    assert set(det.neutralized) == set(POST_TRANSACTION)
    X = build_features(df).head(50)
    shifted = X.assign(newbalanceOrig=X.newbalanceOrig + 1e6, orig_balance_error=123.0, orig_drained=1)
    assert np.allclose(det.score(X), det.score(shifted))


def test_guard_rejects_claims_contradicting_evidence():
    from fraudlens.llm.rationale import EvidencePacket, guard_output
    tx = {"type": "TRANSFER", "amount_bucket": "100k-1M", "hour_of_day": 14, "origin_account_drained": False,
          "destination_is_merchant": False, "destination_previously_empty": True}
    pkt = EvidencePacket(0.9, "high", tx, [{"feature": "amount_to_balance", "direction": "raises risk"}])
    assert guard_output("Rated high risk because the amount is a large share of the balance.", pkt)
    assert not guard_output("The merchant's account was used.", pkt)
    assert not guard_output("It happened late at night.", pkt)
    assert not guard_output("The origin account was drained.", pkt)


def test_guard_rejects_wrong_risk_level_words():
    from fraudlens.llm.rationale import EvidencePacket, guard_output
    tx = {"type": "PAYMENT", "amount_bucket": "<1k", "hour_of_day": 14, "origin_account_drained": False,
          "destination_is_merchant": True, "destination_previously_empty": True}
    pkt = EvidencePacket(0.05, "low", tx, [{"feature": "dest_is_merchant", "direction": "lowers risk"}])
    assert guard_output("This payment is low risk; the merchant destination lowers risk.", pkt)
    assert not guard_output("This indicates a moderate level of risk.", pkt)
    assert not guard_output("The high risk factors include the merchant.", pkt)


def test_template_closing_matches_flag_decision():
    from fraudlens.llm.rationale import (FLAGGED_CLOSING, NOT_FLAGGED_CLOSING, EvidencePacket,
                                         generate_rationale)
    tx = {"type": "CASH_OUT", "amount_bucket": "1k-10k", "hour_of_day": 13, "origin_account_drained": True,
          "destination_is_merchant": False, "destination_previously_empty": False}
    pkt = EvidencePacket(0.55, "medium", tx, [{"feature": "amount_to_balance", "direction": "raises risk"}])
    assert generate_rationale(pkt).text.endswith(FLAGGED_CLOSING)  # default unchanged for offline callers
    assert generate_rationale(pkt, flagged=True).text.endswith(FLAGGED_CLOSING)
    t = generate_rationale(pkt, flagged=False).text
    assert t.endswith(NOT_FLAGGED_CLOSING) and FLAGGED_CLOSING not in t


def test_api_rationale_closing_follows_flag():
    from fastapi.testclient import TestClient
    from fraudlens.api.app import create_app
    from fraudlens.api.service import FraudService
    from fraudlens.llm.rationale import FLAGGED_CLOSING, NOT_FLAGGED_CLOSING
    with TestClient(create_app(FraudService(n_train=8000))) as c:
        base = {"step": 15, "nameOrig": "C1", "nameDest": "M2", "oldbalanceDest": 0, "newbalanceDest": 0}
        legit = c.post("/score", json={**base, "type": "PAYMENT", "amount": 40, "oldbalanceOrg": 900,
                                       "newbalanceOrig": 860}).json()
        fraud = c.post("/score", json={**base, "step": 3, "nameDest": "C2", "type": "TRANSFER", "amount": 250000,
                                       "oldbalanceOrg": 250000, "newbalanceOrig": 0}).json()
        assert not legit["flagged"] and legit["rationale"].endswith(NOT_FLAGGED_CLOSING)
        assert fraud["flagged"] and fraud["rationale"].endswith(FLAGGED_CLOSING)
