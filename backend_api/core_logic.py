
import time
import warnings
import pandas as pd
import numpy as np

# ── Local modules ────────────────────────────────────────────────────────────
from data.generator       import get_all_datasets, CITIES, CITY_AREAS, CITY_FLOOD
from preprocessing.feature_engineering import prepare_single_property
from models.market_value  import MarketValuePredictor
from models.crime_safety  import CrimeSafetyCalculator
from models.flood_risk    import FloodRiskEstimator
from models.pollution     import PollutionAnalyzer
from models.infrastructure import InfrastructureScorer
from models.growth_predictor import GrowthPredictor
from scoring.investment_engine import InvestmentScoringEngine, ScoringInputs

# Global state for models
_MODELS_CACHE = None

def get_city_flood_inputs(city: str) -> dict:
    """Return representative flood inputs for a city."""
    rain_mean, elev_mean = CITY_FLOOD[city]
    return {
        "rainfall_mm":      rain_mean,
        "elevation_m":      elev_mean,
        "flood_history":    1 if rain_mean > 1500 else 0,
        "drainage_quality": 6.0,
        "river_proximity":  8.0,
    }

def initialize_models():
    """Load and train all models once."""
    global _MODELS_CACHE
    if _MODELS_CACHE is not None:
        return _MODELS_CACHE

    datasets = get_all_datasets()
    
    mv_model = MarketValuePredictor()
    mv_metrics = mv_model.train(datasets["property"])

    crime_model = CrimeSafetyCalculator()
    crime_model.fit(datasets["crime"])

    flood_model = FloodRiskEstimator()
    flood_metrics = flood_model.train(datasets["flood"])

    pollution_model = PollutionAnalyzer()
    pollution_model.fit(datasets["aqi"])

    infra_model = InfrastructureScorer()
    infra_model.fit(datasets["infrastructure"])

    growth_model = GrowthPredictor()
    growth_model.fit(datasets["price_history"])

    _MODELS_CACHE = {
        "models": {
            "market_value": mv_model,
            "crime":        crime_model,
            "flood":        flood_model,
            "pollution":    pollution_model,
            "infrastructure": infra_model,
            "growth":       growth_model,
        },
        "metrics": {
            "market_value": mv_metrics,
            "flood":        flood_metrics,
        }
    }
    return _MODELS_CACHE

def run_analysis(city, area, prop_type, size_sqft, bedrooms, age_years, budget_inr):
    """Executes the analysis pipeline."""
    state = initialize_models()
    models = state["models"]

    prop_df = prepare_single_property(
        city=city, area=area, property_type=prop_type,
        size_sqft=size_sqft, bedrooms=bedrooms,
        age_years=age_years, budget=budget_inr,
    )
    
    predicted_price = models["market_value"].predict(prop_df)
    price_fairness_idx = models["market_value"].get_price_fairness_index(predicted_price, budget_inr)
    
    safety_score = models["crime"].get_safety_score(city, area)
    safety_label = models["crime"].interpret_score(safety_score)

    flood_inputs = get_city_flood_inputs(city)
    flood_risk_pct = models["flood"].predict_flood_probability(**flood_inputs)
    flood_label = models["flood"].interpret_probability(flood_risk_pct)

    pollution_result = models["pollution"].analyze(city, area)
    
    infra_result = models["infrastructure"].compute_accessibility(city, area)
    accessibility = infra_result["accessibility_index"]
    infra_label = models["infrastructure"].interpret_score(accessibility)

    forecast = models["growth"].forecast(city, area)
    
    engine = InvestmentScoringEngine()
    inp = ScoringInputs(
        appreciation_pct=forecast["appreciation_pct"],
        safety_score=safety_score,
        accessibility_score=accessibility,
        price_fairness=price_fairness_idx,
        flood_risk_pct=flood_risk_pct,
        pollution_risk=pollution_result["risk_numeric"],
    )
    result = engine.compute(inp)

    return {
        "price": predicted_price,
        "pfi": price_fairness_idx,
        "safety_score": safety_score,
        "safety_label": safety_label,
        "flood_risk_pct": flood_risk_pct,
        "flood_label": flood_label,
        "pollution": pollution_result,
        "accessibility": accessibility,
        "infra_label": infra_label,
        "infra_result": infra_result,
        "forecast": forecast,
        "score_result": {
            "score": result.investment_score,
            "recommendation": result.recommendation,
            "emoji": result.recommendation_emoji,
            "grade": result.investment_grade,
            "confidence": result.confidence_level,
            "summary": result.summary
        }
    }
