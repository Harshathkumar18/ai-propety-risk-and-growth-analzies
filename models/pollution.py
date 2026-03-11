"""
=============================================================================
MODULE: POLLUTION RISK ANALYZER
=============================================================================
Approach  : Rule-based AQI categorization + lookup by city-area
            (WHO/CPCB AQI breakpoints for India)

AQI Breakpoints (India NAAQS-aligned):
  Good       :   0 –  50   → Low Risk
  Satisfactory:  51 – 100   → Low Risk
  Moderate   : 101 – 200   → Moderate Risk
  Poor       : 201 – 300   → High Risk
  Very Poor  : 301 – 400   → High Risk
  Severe     : 401+         → Severe Risk

Note: A ML classifier could be used here, but the CPCB already defines
      deterministic cutoffs based on constituent pollutant concentrations.
      We respect domain standards rather than re-learning them from data.
=============================================================================
"""

import numpy as np
import pandas as pd
from typing import Tuple


# ─────────────────────────────────────────────────────────────────────────────
# AQI BREAKPOINT DEFINITIONS (India NAAQS / CPCB standard)
# ─────────────────────────────────────────────────────────────────────────────

AQI_LEVELS = [
    (0,   50,  "Good",          "🟢 Low",      0.0),
    (51,  100, "Satisfactory",  "🟢 Low",      1.5),
    (101, 200, "Moderate",      "🟡 Moderate", 4.5),
    (201, 300, "Poor",          "🟠 High",     6.5),
    (301, 400, "Very Poor",     "🔴 High",     8.0),
    (401, 999, "Severe",        "🔴 Severe",  10.0),
]


def categorize_aqi(aqi: float) -> Tuple[str, str, float]:
    """
    Returns (category, risk_label, risk_numeric) for a given AQI value.
    risk_numeric ∈ [0, 10] — used in the investment scoring engine.
    """
    for lo, hi, category, risk_label, risk_num in AQI_LEVELS:
        if lo <= aqi <= hi:
            return category, risk_label, risk_num
    # Above 999 — treat as Severe
    return "Severe", "🔴 Severe", 10.0


class PollutionAnalyzer:
    """
    Retrieves area-level AQI data and provides pollution risk assessments.

    Attributes
    ──────────
    _aqi_lookup       : (city, area) → aqi value
    _city_aqi_default : city → mean AQI across areas
    """

    def __init__(self):
        self._aqi_lookup:       dict[tuple[str, str], float] = {}
        self._city_aqi_default: dict[str, float]             = {}
        self._is_fitted = False

    def fit(self, aqi_df: pd.DataFrame) -> "PollutionAnalyzer":
        """
        Parameters
        ──────────
        aqi_df : DataFrame with [city, area, aqi, pm25_ugm3, pm10_ugm3, ...]
        """
        for _, row in aqi_df.iterrows():
            self._aqi_lookup[(row["city"], row["area"])] = float(row["aqi"])

        self._city_aqi_default = aqi_df.groupby("city")["aqi"].mean().round(1).to_dict()
        self._is_fitted = True
        return self

    def get_aqi(self, city: str, area: str) -> float:
        """Return AQI for city-area, falling back to city mean."""
        if not self._is_fitted:
            raise RuntimeError("Call .fit() first.")
        key = (city, area)
        if key in self._aqi_lookup:
            return self._aqi_lookup[key]
        # Partial match
        for (c, a), val in self._aqi_lookup.items():
            if c == city and area.lower() in a.lower():
                return val
        return self._city_aqi_default.get(city, 150.0)

    def analyze(self, city: str, area: str) -> dict:
        """
        Full pollution analysis for a city-area pair.

        Returns dict with:
          aqi, category, risk_label, risk_numeric, health_tips
        """
        aqi = self.get_aqi(city, area)
        category, risk_label, risk_num = categorize_aqi(aqi)

        health_tips = self._get_health_tips(category)

        return {
            "aqi":          round(aqi, 1),
            "category":     category,
            "risk_label":   risk_label,
            "risk_numeric": risk_num,
            "health_tips":  health_tips,
        }

    @staticmethod
    def _get_health_tips(category: str) -> list[str]:
        """Return health recommendations based on AQI category."""
        tips = {
            "Good": [
                "Air quality is ideal for outdoor activities.",
                "No precautions needed.",
            ],
            "Satisfactory": [
                "Air quality is acceptable.",
                "Unusually sensitive individuals should consider limiting prolonged outdoor exertion.",
            ],
            "Moderate": [
                "Sensitive groups (children, elderly, asthma patients) should reduce prolonged outdoor activity.",
                "Consider air purifiers indoors.",
                "Property value may be impacted by air quality perception.",
            ],
            "Poor": [
                "Everyone should reduce prolonged outdoor exertion.",
                "Keep windows closed during peak traffic hours.",
                "Invest in HEPA air purifiers.",
                "Property demand often lower — potential negotiation opportunity.",
            ],
            "Very Poor": [
                "Avoid outdoor activity when possible.",
                "Use N95 masks outdoors.",
                "Significant health hazard — consider long-term location impact.",
            ],
            "Severe": [
                "Emergency conditions — avoid all outdoor activity.",
                "This level of pollution significantly depresses property values.",
                "Consult a doctor if respiratory symptoms emerge.",
            ],
        }
        return tips.get(category, ["Monitor AQI regularly."])
