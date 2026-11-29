"""Hybrid detector: supervised XGBoost + unsupervised IsolationForest.

XGBoost (ref [16]) gives the primary fraud probability; IsolationForest gives an
anomaly score useful for unseen fraud patterns (ref [4] hybrid taxonomy).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from xgboost import XGBClassifier

from fraudlens.features.engineering import FEATURE_NAMES


@dataclass
class FraudDetector:
    threshold: float = 0.5
    anomaly_weight: float = 0.2
    seed: int = 42
    clf: XGBClassifier | None = field(default=None, repr=False)
    iso: IsolationForest | None = field(default=None, repr=False)
    _iso_range: tuple[float, float] = (0.0, 1.0)
    neutralized: tuple[str, ...] = ()  # columns held at 0 (e.g. post-transaction fields for real-time models)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "FraudDetector":
        pos = max(int(y.sum()), 1)
        neg = max(int(len(y) - y.sum()), 1)
        self.clf = XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1, subsample=0.9,
            scale_pos_weight=neg / pos, eval_metric="aucpr",
            random_state=self.seed, n_jobs=2,
        )
        X = self._prep(X)
        self.clf.fit(X, y)
        self.iso = IsolationForest(n_estimators=200, contamination="auto", random_state=self.seed, n_jobs=2)
        self.iso.fit(X)
        raw = -self.iso.score_samples(X)
        self._iso_range = (float(raw.min()), float(raw.max()))
        return self

    def _prep(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[FEATURE_NAMES]
        return X.assign(**{c: 0.0 for c in self.neutralized}) if self.neutralized else X

    def _check(self) -> None:
        if self.clf is None or self.iso is None:
            raise RuntimeError("detector not fitted")

    def anomaly_score(self, X: pd.DataFrame) -> np.ndarray:
        """Isolation-forest anomaly score scaled to [0, 1] (higher = more anomalous)."""
        self._check()
        lo, hi = self._iso_range
        raw = -self.iso.score_samples(self._prep(X))
        return np.clip((raw - lo) / max(hi - lo, 1e-9), 0.0, 1.0)

    def fraud_proba(self, X: pd.DataFrame) -> np.ndarray:
        self._check()
        return self.clf.predict_proba(self._prep(X))[:, 1]

    def components(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        """Weighted parts of the blend; they sum to score(X). SHAP explains only the XGBoost part."""
        w = self.anomaly_weight
        return {"xgboost_weighted": (1 - w) * self.fraud_proba(X), "anomaly_weighted": w * self.anomaly_score(X)}

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Blended risk score in [0, 1]."""
        c = self.components(X)
        return c["xgboost_weighted"] + c["anomaly_weighted"]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.score(X) >= self.threshold).astype(int)

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "FraudDetector":
        return joblib.load(path)
