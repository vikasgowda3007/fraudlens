# FraudLens
Explainable LLM-assisted detection of fraudulent real-time banking transactions (CSE 543, Group 6).

Pipeline: PaySim-schema data -> features + anonymization -> XGBoost + IsolationForest -> SHAP/LIME -> constrained LLM rationale -> FastAPI/dashboard.

## Status
| Module | Path | State |
|---|---|---|
| Data (PaySim loader + synthetic generator) | `data/paysim.py` | done, tested |
| Feature engineering | `features/engineering.py` | done, tested |
| Anonymization / de-identified summaries | `features/anonymize.py` | done, tested |
| Hybrid detector (XGBoost + IsolationForest) | `models/` | done, tested |
| Evaluation (PR-AUC, F1, FPR, latency) | `evaluation/` | done, tested |
| SHAP explanations | `xai/shap_explainer.py` | done, tested |
| LIME cross-check | `xai/lime_explainer.py` | done, tested |
| Constrained LLM rationale (+ privacy scan, output guard, fallback) | `llm/rationale.py` | done, tested (template + HF local client; HF client not exercised offline) |
| Phishing text track (synthetic corpus, TF-IDF+LR) | `phishing/` | done, tested (synthetic only) |
| FastAPI + dashboard + SQLite feedback | `api/` | done, tested, live-run verified |

## Run
    python3 -m venv .venv && . .venv/bin/activate && pip install -e . pytest
    # macOS: brew install libomp (needed by xgboost)
    pytest
    python -m fraudlens.models.train --n 30000 --out artifacts   # or --csv PaySim.csv

    uvicorn fraudlens.api.app:app --port 8000     # dashboard at /
    python -m fraudlens.models.train --ablation   # full vs. pre-transaction vs. no balance features
    python -m fraudlens.models.train --realtime   # pre-transaction (real-time) feature set only
    FRAUDLENS_MODEL=artifacts/detector.joblib uvicorn fraudlens.api.app:app   # serve the evaluated artifact

## Analyst dashboard
Open `http://127.0.0.1:8000/` after starting the API. Pick a quick scenario (A account takeover, B everyday
payment, C legitimate cash-out), press **Score** (Ctrl/Cmd+Enter), and read the risk gauge, score breakdown
(0.8 x XGBoost + 0.2 x anomaly), SHAP drivers, rationale, phishing and privacy notes. Record a verdict with your
name; every verdict is kept in the audit trail. The alert queue filters by flagged / awaiting review / reviewed.
`?theme=dark` or `?theme=light` forces a theme; `#alert=<id>` opens a specific alert.

Optional local LLM rationale (Qwen2.5-0.5B-Instruct, ~1 GB download on first use):

    pip install -e ".[llm]"
    FRAUDLENS_LLM=preload uvicorn fraudlens.api.app:app --port 8000   # or use "Load Qwen model" in the UI

LLM text is checked by the output guard (identifiers, numbers, account-action advice, flags and risk level that
contradict the evidence) and falls back to the deterministic template if rejected.

## Experiments (scripts behind the final report)
`experiments/exp_ablation_seeds.py`, `exp_shap_lime_phishing_demo.py`, `exp_local_llm_guard.py`, `make_figures.py`
reproduce Sections 5.6-5.7 of the report; `exp_realtime_and_parity.py` adds the post-review checks.
Report results were produced at commit `bbde6ac`; the fixes below change the seed-42 numbers slightly
(XGBoost PR-AUC 0.996 -> 0.986, five-seed 0.990 -> 0.988).

## Post-review fixes (deficiency response, Dec 2026)
- Direction-aware balance residuals (CASH_IN no longer yields a nonzero error) and generator CASH_IN destination debit.
- `POST_TRANSACTION` fields and `--realtime` model: five-seed PR-AUC 0.895 +/- 0.017 without post-transaction data.
- API reports `score_components` (0.8 x XGBoost + 0.2 x anomaly); SHAP drivers labelled as the XGBoost component.
- Service loads the evaluated artifact (`FRAUDLENS_MODEL`) or trains on the same 30,000-row seed-42 corpus.
- Append-only `feedback_events` audit table (reviewer, timestamp; UPDATE/DELETE blocked) and `GET /alerts/{id}/history`.
- Output guard blocks account-action advice in any word order ("the account should be closed").

Evaluation uses a temporal split by `step`. Ablation shows PR-AUC falls ~0.99 -> ~0.70 without balance features (~0.90 with pre-transaction features only): PaySim fraud is largely a deterministic drain pattern, so treat headline scores with caution.
The phishing track runs on a template-generated corpus (PaySim has no message data); its scores prove plumbing, not real-world accuracy.

Synthetic data is a stand-in for the real PaySim CSV (Kaggle); numbers on it are not comparable to published results.
Research notes: `docs/RESEARCH.md`; source checks for the deficiency response: `docs/RESEARCH_DEFICIENCIES.md`.
