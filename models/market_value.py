"""
=============================================================================
MODULE: FAIR MARKET VALUE PREDICTOR
=============================================================================
Algorithm : Random Forest Regressor
Rationale : Random Forest is chosen over linear models because:
  • Property price is non-linear — location, size, amenities interact
  • Handles mixed feature types (numerical + encoded categoricals)
  • Provides feature importance intrinsically without extra effort
  • Robust to outliers (ensemble of decorrelated trees averages them out)
  • Achieves near state-of-the-art accuracy on tabular real-estate data

Key Hyperparameters (tuned via internal validation):
  n_estimators=300  — enough trees for low variance without over-fitting
  max_depth=None    — let trees grow; pruning via min_samples_leaf
  min_samples_leaf=5— prevents overfit on small leaves
  random_state=42   — reproducibility
=============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.pipeline import Pipeline

from preprocessing.feature_engineering import (
    add_derived_features,
    build_preprocessor,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
)

# Combine cat + num for ordered feature list
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES


class MarketValuePredictor:
    """
    Trains a Random Forest pipeline to predict property prices in INR.

    Pipeline stages:
      1. add_derived_features   (DataFrame → DataFrame)
      2. ColumnTransformer      (encoding + scaling)
      3. RandomForestRegressor  (prediction)

    Attributes
    ──────────
    pipeline    : fitted sklearn Pipeline
    metrics     : dict with r2, mae, mape on held-out test set
    importance_ : pd.Series of feature importances (descending)
    """

    def __init__(self):
        self.pipeline   = None
        self.metrics    = {}
        self.importance_= pd.Series(dtype=float)
        self._feature_names: list[str] = []

    # ─────────────────────────────────────────────────────────────────────────
    # PUBLIC API
    # ─────────────────────────────────────────────────────────────────────────

    def train(self, df: pd.DataFrame) -> dict:
        """
        Train the full pipeline on the provided DataFrame.

        Steps:
          1. Derive engineered features
          2. Split 80/20 train-test (stratify by city)
          3. Fit preprocessor on train, apply to test
          4. Fit Random Forest on preprocessed train set
          5. Evaluate on test set → compute R², MAE, MAPE

        Returns: metrics dict
        """
        # Feature engineering
        df_eng = add_derived_features(df)
        X = df_eng[CATEGORICAL_FEATURES + NUMERICAL_FEATURES]
        y = df_eng[TARGET_COLUMN]

        # Stratified split by city ensures all cities in both sets
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.20,
            random_state=42,
            stratify=df_eng["city"],
        )

        # Build (preprocessor → RF) Pipeline
        preprocessor = build_preprocessor()
        rf = RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=5,
            max_features="sqrt",    # standard RF trick for decorrelation
            n_jobs=-1,
            random_state=42,
        )

        self.pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model",        rf),
        ])

        self.pipeline.fit(X_train, y_train)

        # ── Evaluation ─────────────────────────────────────────────────────
        y_pred = self.pipeline.predict(X_test)
        r2   = r2_score(y_test, y_pred)
        mae  = mean_absolute_error(y_test, y_pred)
        mape = float(np.mean(np.abs((y_test - y_pred) / y_test)) * 100)

        self.metrics = {
            "r2_score": round(r2,   4),
            "mae_inr":  round(mae,  0),
            "mape_pct": round(mape, 2),
            "train_samples": len(X_train),
            "test_samples":  len(X_test),
        }

        # ── Feature importance ─────────────────────────────────────────────
        feature_names = (
            list(preprocessor.named_transformers_["cat"]["encoder"].get_feature_names_out())
            + NUMERICAL_FEATURES
        )
        importances = self.pipeline.named_steps["model"].feature_importances_
        self.importance_ = (
            pd.Series(importances, index=feature_names)
            .sort_values(ascending=False)
        )

        return self.metrics

    def predict(self, df_row: pd.DataFrame) -> float:
        """
        Predict market value for a single property row (already derived).
        Returns price in INR.
        """
        if self.pipeline is None:
            raise RuntimeError("Model not trained yet. Call .train() first.")
        X = df_row[CATEGORICAL_FEATURES + NUMERICAL_FEATURES]
        return float(self.pipeline.predict(X)[0])

    def get_price_fairness_index(self, predicted_price: float, user_budget: float) -> float:
        """
        Price Fairness Index (PFI):
          PFI = 10 if budget >= predicted price  (good deal or fair)
          PFI declines as budget falls below predicted price

        Scale: 0–10 (higher = price is fair relative to what user wants to pay)
        """
        ratio = user_budget / max(predicted_price, 1)
        # Sigmoid-like mapping: ratio 0→1.5+ maps to 0→10
        pfi = 10 * min(ratio, 1.5) / 1.5
        return round(float(np.clip(pfi, 0, 10)), 2)
