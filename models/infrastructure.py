"""
=============================================================================
MODULE: INFRASTRUCTURE & ACCESSIBILITY SCORER
=============================================================================
Approach: Weighted multi-dimensional scoring

Accessibility dimensions (weights):
  Schools nearby (×2 per school, max capped)     — 20%
  Hospitals nearby (×2.5 per hospital, capped)   — 20%
  Metro distance (inverted exponential decay)    — 25%
  Bus route count (log-scaled)                   — 15%
  Markets nearby (×1.5, capped)                  — 10%
  Park proximity (inverted exponential decay)    — 10%

All sub-scores are individually mapped to [0,10] before weighting.
The final Accessibility Index is ∈ [0, 10].
=============================================================================
"""

import numpy as np
import pandas as pd
from typing import Tuple


# ─────────────────────────────────────────────────────────────────────────────
# SCORING WEIGHTS
# ─────────────────────────────────────────────────────────────────────────────

INFRA_WEIGHTS = {
    "school_score":    0.20,
    "hospital_score":  0.20,
    "metro_score":     0.25,
    "bus_score":       0.15,
    "market_score":    0.10,
    "park_score":      0.10,
}


def _distance_score(distance_km: float, ideal_km: float = 0.5, max_km: float = 10.0) -> float:
    """
    Convert distance to a 0-10 score using exponential decay.
    Ideal distance (ideal_km) → score 10
    max_km or beyond          → score ~0
    """
    if distance_km <= ideal_km:
        return 10.0
    normalized = (distance_km - ideal_km) / (max_km - ideal_km)
    score = 10 * np.exp(-2 * normalized)
    return float(np.clip(score, 0, 10))


def score_from_count(count: int, full_score_at: int = 5) -> float:
    """Linearly map count → [0, 10]; saturates at full_score_at."""
    return float(np.clip(count / full_score_at * 10, 0, 10))


class InfrastructureScorer:
    """
    Computes an Accessibility Index (0–10) for a given city-area pair.

    Uses the infrastructure dataset to look up proximity / count data,
    then applies the weighted multi-dimensional scoring formula.
    """

    def __init__(self):
        self._lookup:        dict[tuple[str, str], dict] = {}
        self._city_defaults: dict[str, dict]             = {}
        self._is_fitted = False

    def fit(self, infra_df: pd.DataFrame) -> "InfrastructureScorer":
        """
        Parameters
        ──────────
        infra_df : DataFrame with columns:
            city, area, schools_within_3km, hospitals_within_3km,
            metro_distance_km, bus_routes_count,
            markets_within_3km, park_distance_km
        """
        for _, row in infra_df.iterrows():
            key = (row["city"], row["area"])
            self._lookup[key] = {
                "schools":    int(row["schools_within_3km"]),
                "hospitals":  int(row["hospitals_within_3km"]),
                "metro_km":   float(row["metro_distance_km"]),
                "bus_routes": int(row["bus_routes_count"]),
                "markets":    int(row["markets_within_3km"]),
                "park_km":    float(row["park_distance_km"]),
            }

        # City-level defaults
        for city, group in infra_df.groupby("city"):
            self._city_defaults[city] = {
                "schools":    group["schools_within_3km"].mean(),
                "hospitals":  group["hospitals_within_3km"].mean(),
                "metro_km":   group["metro_distance_km"].mean(),
                "bus_routes": group["bus_routes_count"].mean(),
                "markets":    group["markets_within_3km"].mean(),
                "park_km":    group["park_distance_km"].mean(),
            }

        self._is_fitted = True
        return self

    def _get_raw(self, city: str, area: str) -> dict:
        """Retrieve raw infra data for a city-area, with fallback."""
        key = (city, area)
        if key in self._lookup:
            return self._lookup[key]
        for (c, a), val in self._lookup.items():
            if c == city and area.lower() in a.lower():
                return val
        return self._city_defaults.get(city, {
            "schools": 3, "hospitals": 2, "metro_km": 3.0,
            "bus_routes": 5, "markets": 4, "park_km": 1.5,
        })

    def compute_accessibility(self, city: str, area: str) -> dict:
        """
        Compute full accessibility breakdown and final weighted index.

        Returns dict with individual sub-scores and final index.
        """
        if not self._is_fitted:
            raise RuntimeError("Call .fit() first.")

        raw = self._get_raw(city, area)

        sub_scores = {
            "school_score":   score_from_count(raw["schools"],   full_score_at=8),
            "hospital_score": score_from_count(raw["hospitals"],  full_score_at=5),
            "metro_score":    _distance_score(raw["metro_km"],   ideal_km=0.5, max_km=8.0),
            "bus_score":      score_from_count(raw["bus_routes"], full_score_at=12),
            "market_score":   score_from_count(raw["markets"],   full_score_at=10),
            "park_score":     _distance_score(raw["park_km"],    ideal_km=0.5, max_km=5.0),
        }

        # Weighted sum
        final_score = sum(
            sub_scores[key] * weight
            for key, weight in INFRA_WEIGHTS.items()
        )

        return {
            "accessibility_index": round(float(np.clip(final_score, 0, 10)), 2),
            "sub_scores":          {k: round(v, 2) for k, v in sub_scores.items()},
            "raw_data":            raw,
        }

    @staticmethod
    def interpret_score(score: float) -> str:
        if score >= 8.5: return "🟢 Excellent Connectivity"
        elif score >= 7: return "🟢 Good Connectivity"
        elif score >= 5: return "🟡 Average Connectivity"
        elif score >= 3: return "🟠 Below Average"
        else:            return "🔴 Poor Connectivity"
