"""
=============================================================================
MODULE: INVESTMENT SCORING ENGINE
=============================================================================
Formula (as specified):
  Score =   0.30 × Appreciation%_normalized
          + 0.20 × Safety Score
          + 0.15 × Accessibility Score
          + 0.15 × Price Fairness Index
          − 0.10 × Flood Risk% (normalized to 0–10)
          − 0.10 × Pollution Risk (0–10)

Each component is first normalized to [0, 10] before weighting.
The raw weighted sum is then normalized to produce a final [0, 10] score.

Recommendation thresholds:
  ≥ 7.5  → STRONG BUY
  ≥ 5.5  → MODERATE RISK
  < 5.5  → AVOID
=============================================================================
"""

import numpy as np
from dataclasses import dataclass, field


# ─────────────────────────────────────────────────────────────────────────────
# INPUT / OUTPUT DATACLASSES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ScoringInputs:
    """All component scores (on 0–10 or 0–100 % scale) needed for scoring."""
    appreciation_pct:   float   # Expected 5-year total appreciation %
    safety_score:       float   # Crime safety 0–10
    accessibility_score:float   # Infrastructure 0–10
    price_fairness:     float   # 0–10 (10 = very fair price)
    flood_risk_pct:     float   # 0–100% probability
    pollution_risk:     float   # 0–10 numeric (from AQI categorization)


@dataclass
class ScoringResult:
    """Complete investment analysis output."""
    # Raw contributions before normalization
    components: dict = field(default_factory=dict)
    # Final score and interpretation
    raw_weighted_sum:  float = 0.0
    investment_score:  float = 0.0
    recommendation:    str   = ""
    recommendation_emoji: str = ""
    investment_grade:  str   = ""
    confidence_level:  str   = ""
    summary:           str   = ""


# ─────────────────────────────────────────────────────────────────────────────
# ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class InvestmentScoringEngine:
    """
    Computes a final 0–10 Investment Score and recommendation.

    Design decisions:
    ─────────────────
    1. Appreciation% is normalized against a reasonable range [0, 80%] over
       5 years (i.e., 0% → 0, 80%+ → 10). 5-yr appreciation of 60% ≈ 10% CAGR.

    2. Flood Risk % (0–100) is divided by 10 to get a 0–10 risk value.

    3. We subtract risk factors (flood, pollution) rather than adding inverted
       scores. This preserves semantic clarity: the formula deducts points
       for each risk, rather than adding "safety" points.

    4. The formula's minimum possible raw weighted sum is bounded:
       max positive contribution ≈ (0.30+0.20+0.15+0.15)×10 = 8.0
       max negative deduction    ≈ (0.10+0.10)×10 = 2.0
       So raw sum ∈ [-2, 8]. We normalize linearly to [0, 10].
    """

    # Normalization bounds for the raw weighted sum
    RAW_MIN = -2.0
    RAW_MAX =  8.0

    # Appreciation normalization ceiling (5-year %)
    APPRECIATION_CEILING = 80.0

    # ─────────────────────────────────────────────────────────────────────────
    # WEIGHTS (must sum to 0 for positive and 0 for negative; see formula)
    # ─────────────────────────────────────────────────────────────────────────
    WEIGHTS = {
        "appreciation":   +0.30,
        "safety":         +0.20,
        "accessibility":  +0.15,
        "price_fairness": +0.15,
        "flood_risk":     -0.10,
        "pollution_risk": -0.10,
    }

    def compute(self, inputs: ScoringInputs) -> ScoringResult:
        """
        Compute investment score from the provided component inputs.
        """
        # ── Normalize components to 0–10 ──────────────────────────────────
        appreciation_norm = np.clip(
            inputs.appreciation_pct / self.APPRECIATION_CEILING * 10,
            0, 10
        )
        safety_norm      = np.clip(inputs.safety_score,        0, 10)
        access_norm      = np.clip(inputs.accessibility_score, 0, 10)
        fairness_norm    = np.clip(inputs.price_fairness,      0, 10)
        flood_norm       = np.clip(inputs.flood_risk_pct / 10, 0, 10)
        pollution_norm   = np.clip(inputs.pollution_risk,      0, 10)

        # ── Weighted contributions ─────────────────────────────────────────
        components = {
            "appreciation":   round(self.WEIGHTS["appreciation"]  * appreciation_norm, 4),
            "safety":         round(self.WEIGHTS["safety"]        * safety_norm,       4),
            "accessibility":  round(self.WEIGHTS["accessibility"] * access_norm,       4),
            "price_fairness": round(self.WEIGHTS["price_fairness"]* fairness_norm,     4),
            "flood_risk":     round(self.WEIGHTS["flood_risk"]    * flood_norm,        4),
            "pollution_risk": round(self.WEIGHTS["pollution_risk"]* pollution_norm,    4),
        }

        raw_sum = sum(components.values())

        # ── Normalize raw_sum → [0, 10] ───────────────────────────────────
        investment_score = (raw_sum - self.RAW_MIN) / (self.RAW_MAX - self.RAW_MIN) * 10
        investment_score = float(np.clip(investment_score, 0, 10))
        investment_score = round(investment_score, 2)

        # ── Recommendation ────────────────────────────────────────────────
        recommendation, emoji, grade, confidence, summary = \
            self._interpret(investment_score, inputs)

        return ScoringResult(
            components=components,
            raw_weighted_sum=round(raw_sum, 4),
            investment_score=investment_score,
            recommendation=recommendation,
            recommendation_emoji=emoji,
            investment_grade=grade,
            confidence_level=confidence,
            summary=summary,
        )

    # ─────────────────────────────────────────────────────────────────────────

    def _interpret(self, score: float, inp: ScoringInputs):
        """Return (recommendation, emoji, grade, confidence, summary)."""

        if score >= 7.5:
            rec       = "STRONG BUY"
            emoji     = "🚀"
            grade     = "A"
            confidence= "High" if score >= 8.5 else "Moderate-High"
            summary   = (
                f"This property shows excellent investment potential with a {score}/10 score. "
                f"Strong appreciation outlook ({inp.appreciation_pct:.1f}% over 5 years), "
                f"good safety ({inp.safety_score:.1f}/10), and manageable risks."
            )
        elif score >= 5.5:
            rec       = "MODERATE RISK"
            emoji     = "⚠️"
            grade     = "B"
            confidence= "Moderate"
            summary   = (
                f"This property has acceptable investment potential ({score}/10) but carries "
                f"some risk factors. Conduct thorough due diligence before committing."
            )
        else:
            rec       = "AVOID"
            emoji     = "🚫"
            grade     = "C"
            confidence= "Low" if score < 3.5 else "Moderate-Low"
            risk_note = ""
            if inp.flood_risk_pct > 40:
                risk_note += f" High flood risk ({inp.flood_risk_pct:.0f}%)."
            if inp.pollution_risk > 6:
                risk_note += " Severe pollution."
            if inp.safety_score < 4:
                risk_note += " High crime area."
            summary   = (
                f"This property scores {score}/10 — not recommended for investment.{risk_note} "
                f"Consider alternatives with better risk profiles."
            )

        return rec, emoji, grade, confidence, summary

    # ─────────────────────────────────────────────────────────────────────────
    # SENSITIVITY ANALYSIS
    # ─────────────────────────────────────────────────────────────────────────

    def sensitivity_analysis(self, inputs: ScoringInputs) -> list[dict]:
        """
        Show how ±20% change in each component affects the final score.
        Useful for 'what-if' scenario display in the dashboard.
        """
        baseline = self.compute(inputs).investment_score
        results  = []

        for attr, label in [
            ("appreciation_pct", "Appreciation %"),
            ("safety_score",     "Safety Score"),
            ("flood_risk_pct",   "Flood Risk %"),
            ("pollution_risk",   "Pollution Risk"),
        ]:
            orig_val = getattr(inputs, attr)

            # +20%
            inp_up = ScoringInputs(**{**inputs.__dict__, attr: orig_val * 1.2})
            score_up = self.compute(inp_up).investment_score

            # -20%
            inp_dn = ScoringInputs(**{**inputs.__dict__, attr: orig_val * 0.8})
            score_dn = self.compute(inp_dn).investment_score

            results.append({
                "component": label,
                "score_down_20pct": round(score_dn, 2),
                "baseline":         round(baseline, 2),
                "score_up_20pct":   round(score_up, 2),
                "impact":           round(score_up - score_dn, 2),
            })

        return sorted(results, key=lambda r: r["impact"], reverse=True)
