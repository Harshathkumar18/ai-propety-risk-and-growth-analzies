"""
=============================================================================
MODULE: CRIME SAFETY SCORE CALCULATOR
=============================================================================
Approach  : Lookup-based normalization
Algorithm : No supervised model here — crime data is typically not predictive
            from property features alone. Instead we use area-level crime
            indices and normalize them to a 0–10 safety scale:
              Safety Score = 10 − (crime_index / 100) × 10
            i.e., lower crime → higher safety score.

Fallback  : If the specific area is not found, city-level average is used.
=============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


class CrimeSafetyCalculator:
    """
    Computes a Crime Safety Score (0–10) for a given city-area pair.

    Higher score = safer area.

    Internal:
      _lookup : dict  (city, area) → normalized_safety_score
    """

    def __init__(self):
        self._lookup:        dict[tuple[str, str], float] = {}
        self._city_defaults: dict[str, float]             = {}
        self._is_fitted = False

    # ─────────────────────────────────────────────────────────────────────────
    # FIT
    # ─────────────────────────────────────────────────────────────────────────

    def fit(self, crime_df: pd.DataFrame) -> "CrimeSafetyCalculator":
        """
        Parameters
        ──────────
        crime_df : DataFrame with columns [city, area, crime_index]
                   crime_index ∈ [0, 100] — higher = more crime
        """
        df = crime_df.copy()

        # Normalize crime_index across all entries to 0–10 scale (inverted)
        scaler = MinMaxScaler(feature_range=(0, 10))
        df["safety_score"] = 10 - scaler.fit_transform(df[["crime_index"]]).flatten()
        df["safety_score"] = df["safety_score"].clip(0, 10).round(2)

        # Build lookup table
        for _, row in df.iterrows():
            key = (row["city"], row["area"])
            self._lookup[key] = float(row["safety_score"])

        # City-level defaults (mean safety across areas)
        self._city_defaults = (
            df.groupby("city")["safety_score"].mean().round(2).to_dict()
        )

        self._is_fitted = True
        return self

    # ─────────────────────────────────────────────────────────────────────────
    # SCORE
    # ─────────────────────────────────────────────────────────────────────────

    def get_safety_score(self, city: str, area: str) -> float:
        """
        Returns the crime safety score (0–10) for the given city-area pair.
        Falls back to city mean if the exact area is not in the dataset.
        """
        if not self._is_fitted:
            raise RuntimeError("Fit the calculator first using .fit(crime_df)")

        key = (city, area)
        if key in self._lookup:
            return self._lookup[key]

        # Fuzzy fallback: try partial area match
        for (c, a), score in self._lookup.items():
            if c == city and area.lower() in a.lower():
                return score

        # City-level fallback
        return self._city_defaults.get(city, 5.0)

    def get_all_scores(self) -> pd.DataFrame:
        """Return all city-area safety scores as a DataFrame."""
        records = [
            {"city": c, "area": a, "safety_score": s}
            for (c, a), s in self._lookup.items()
        ]
        return pd.DataFrame(records).sort_values(["city", "safety_score"], ascending=[True, False])

    def interpret_score(self, score: float) -> str:
        """Human-readable interpretation of a safety score."""
        if score >= 8:   return "🟢 Very Safe"
        elif score >= 6: return "🟡 Moderately Safe"
        elif score >= 4: return "🟠 Below Average Safety"
        else:            return "🔴 High Crime Risk"
