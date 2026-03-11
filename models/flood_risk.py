"""
=============================================================================
MODULE: FLOOD RISK PROBABILITY ESTIMATOR
=============================================================================
Algorithm : Logistic Regression

WHY LOGISTIC REGRESSION?
───────────────────────────────────────────────────────────────────────────
Flood risk is a BINARY classification problem: flood occurred (1) or not (0).
Logistic Regression is the canonical and most interpretable choice here:
  • The sigmoid function maps any linear combination of features to [0, 1],
    producing a proper probability estimate — critical for risk communication.
  • Coefficients are directly interpretable: a positive coefficient for
    'annual_rainfall_mm' tells stakeholders "higher rainfall → higher flood risk".
  • Assumes linear decision boundary in log-odds space, which is appropriate
    for environmental risk factors that have known monotonic relationships
    (higher rainfall = more risk, higher elevation = less risk).
  • Outperforms more complex models on small-to-medium tabular data with
    well-understood features, reducing over-fitting risk.
  • Computationally lightweight — critical for real-time UI responsiveness.

Features Used:
  annual_rainfall_mm, elevation_m, flood_history, drainage_quality,
  river_proximity_km

Target: flood_occurred (0 / 1)
Output: probability of flood ∈ [0, 100] %
=============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, classification_report


FLOOD_FEATURES = [
    "annual_rainfall_mm",
    "elevation_m",
    "flood_history",
    "drainage_quality",
    "river_proximity_km",
]
FLOOD_TARGET = "flood_occurred"


class FloodRiskEstimator:
    """
    Logistic Regression model for flood probability estimation.

    Attributes
    ──────────
    pipeline      : (StandardScaler → LogisticRegression)
    metrics       : ROC-AUC, precision, recall on test set
    coefficients_ : named feature coefficients for interpretability
    """

    def __init__(self):
        self.pipeline       = None
        self.metrics        = {}
        self.coefficients_  = pd.Series(dtype=float)

    # ─────────────────────────────────────────────────────────────────────────
    # TRAIN
    # ─────────────────────────────────────────────────────────────────────────

    def train(self, flood_df: pd.DataFrame) -> dict:
        """
        Train Logistic Regression on the flood dataset.

        Steps:
          1. Extract features & target
          2. 80/20 train-test split
          3. Scale features (LR is sensitive to scale)
          4. Fit LR with L2 regularization (C=1.0)
          5. Compute ROC-AUC on test set
        """
        df = flood_df.dropna(subset=FLOOD_FEATURES + [FLOOD_TARGET])
        X = df[FLOOD_FEATURES]
        y = df[FLOOD_TARGET]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )

        # Logistic Regression with standard scaling
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model",  LogisticRegression(
                C=1.0,                # L2 regularization strength
                max_iter=500,
                solver="lbfgs",
                class_weight="balanced",  # handles class imbalance
                random_state=42,
            )),
        ])

        self.pipeline.fit(X_train, y_train)

        # Evaluation
        y_prob = self.pipeline.predict_proba(X_test)[:, 1]
        y_pred = self.pipeline.predict(X_test)
        roc_auc = roc_auc_score(y_test, y_prob)

        report = classification_report(y_test, y_pred, output_dict=True)
        self.metrics = {
            "roc_auc":  round(roc_auc, 4),
            "precision": round(report["1"]["precision"], 4),
            "recall":    round(report["1"]["recall"],    4),
            "f1_score":  round(report["1"]["f1-score"],  4),
        }

        # Named coefficients for interpretability display
        scaler = self.pipeline.named_steps["scaler"]
        coefs  = self.pipeline.named_steps["model"].coef_[0]
        self.coefficients_ = pd.Series(coefs, index=FLOOD_FEATURES).sort_values(ascending=False)

        return self.metrics

    # ─────────────────────────────────────────────────────────────────────────
    # PREDICT
    # ─────────────────────────────────────────────────────────────────────────

    def predict_flood_probability(
        self,
        rainfall_mm:     float,
        elevation_m:     float,
        flood_history:   int,
        drainage_quality:float,
        river_proximity: float,
    ) -> float:
        """
        Predict flood probability as a percentage [0, 100].

        Parameters are individual feature values for the target property/area.
        If no exact values are available, the caller should use city-level averages.
        """
        if self.pipeline is None:
            raise RuntimeError("Model not trained. Call .train() first.")

        row = pd.DataFrame([{
            "annual_rainfall_mm": rainfall_mm,
            "elevation_m":        elevation_m,
            "flood_history":      flood_history,
            "drainage_quality":   drainage_quality,
            "river_proximity_km": river_proximity,
        }])
        prob = float(self.pipeline.predict_proba(row)[0, 1])
        return round(prob * 100, 2)

    @staticmethod
    def interpret_probability(prob_pct: float) -> str:
        """Human-readable flood risk category."""
        if prob_pct < 15:  return "🟢 Low Flood Risk"
        elif prob_pct < 40: return "🟡 Moderate Flood Risk"
        elif prob_pct < 65: return "🟠 High Flood Risk"
        else:               return "🔴 Very High Flood Risk"

    @staticmethod
    def algorithm_explanation() -> str:
        """Return a markdown explanation of why LR was chosen (shown in UI)."""
        return """
### Why Logistic Regression for Flood Risk?
Flood risk estimation is a **binary classification** problem — either a location 
is prone to flooding or it isn't. Logistic Regression is the ideal algorithm because:

| Reason | Detail |
|--------|--------|
| **Probabilistic output** | The sigmoid function naturally maps any real number to [0,1], giving us a *calibrated probability*, not just a class label |
| **Interpretability** | Each coefficient directly represents the log-odds change per unit of that feature |
| **Monotonic relationships** | Rainfall ↑ → flood risk ↑; Elevation ↑ → flood risk ↓; these linear log-odds assumptions hold well for environmental data |
| **Regularization** | L2 penalty (C=1.0) prevents overfitting on moderate-sized data |
| **Speed** | Trains in milliseconds — critical for real-time interactive dashboards |
"""
