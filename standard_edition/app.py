"""
=============================================================================
AI PROPERTY RISK & FUTURE GROWTH ANALYZER
Main Streamlit Application
=============================================================================
Architecture  : Modular — UI (app.py) → Scoring Engine → ML Models → Data
Framework     : Streamlit 1.32+
Theme         : Dark mode, Indigo-Violet accent palette
=============================================================================
"""

import time
import warnings
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import os
import sys

# Ensure parent directory is in path for module imports
PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PARENT_DIR not in sys.path:
    sys.path.append(PARENT_DIR)

warnings.filterwarnings("ignore")

# ─── Local modules ────────────────────────────────────────────────────────────
from data.generator       import get_all_datasets, CITIES, CITY_AREAS
from preprocessing.feature_engineering import prepare_single_property
from models.market_value  import MarketValuePredictor
from models.crime_safety  import CrimeSafetyCalculator
from models.flood_risk    import FloodRiskEstimator, FLOOD_FEATURES
from models.pollution     import PollutionAnalyzer
from models.infrastructure import InfrastructureScorer
from models.growth_predictor import GrowthPredictor
from scoring.investment_engine import InvestmentScoringEngine, ScoringInputs
from utils.visualization  import (
    plot_feature_importance,
    plot_growth_forecast,
    plot_investment_gauge,
    plot_radar_chart,
    plot_infra_scores,
    plot_sensitivity,
    plot_model_metrics,
)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Property Risk & Growth Analyzer",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
/* ── Import Google Font ────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
}

/* ── Global background ─────────────────────────────────────────────────── */
.stApp {
    background: linear-gradient(135deg, #0A0F1F 0%, #0F172A 50%, #0A0F1F 100%);
}

/* ── Sidebar ───────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: rgba(15, 23, 42, 0.95) !important;
    border-right: 1px solid rgba(99, 102, 241, 0.2) !important;
}

/* ── Metric cards ──────────────────────────────────────────────────────── */
.metric-card {
    background: linear-gradient(135deg, #1E293B 0%, #1a2744 100%);
    border: 1px solid rgba(99, 102, 241, 0.25);
    border-radius: 16px;
    padding: 20px 24px;
    text-align: center;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #6366F1, #8B5CF6, #06B6D4);
}
.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 12px 40px rgba(99, 102, 241, 0.2);
}
.metric-value {
    font-size: 2rem;
    font-weight: 800;
    margin: 8px 0 4px;
    background: linear-gradient(135deg, #6366F1, #8B5CF6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.metric-label {
    font-size: 0.78rem;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-weight: 600;
}
.metric-sub {
    font-size: 0.85rem;
    color: #CBD5E1;
    margin-top: 4px;
}

/* ── Hero header ───────────────────────────────────────────────────────── */
.hero-header {
    background: linear-gradient(135deg, rgba(99,102,241,0.15) 0%, rgba(139,92,246,0.10) 100%);
    border: 1px solid rgba(99,102,241,0.25);
    border-radius: 20px;
    padding: 32px 40px;
    margin-bottom: 32px;
    position: relative;
    overflow: hidden;
}
.hero-header::after {
    content: '🏙️';
    position: absolute;
    right: 40px; top: 50%;
    transform: translateY(-50%);
    font-size: 4rem;
    opacity: 0.15;
}
.hero-title {
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #6366F1 0%, #8B5CF6 50%, #06B6D4 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
    line-height: 1.2;
}
.hero-subtitle {
    color: #94A3B8;
    font-size: 1.05rem;
    margin-top: 8px;
    font-weight: 400;
}

/* ── Section headers ───────────────────────────────────────────────────── */
.section-header {
    font-size: 1.15rem;
    font-weight: 700;
    color: #E2E8F0;
    padding: 10px 0 6px;
    border-bottom: 2px solid rgba(99,102,241,0.4);
    margin-bottom: 20px;
    letter-spacing: 0.02em;
}

/* ── Recommendation banner ─────────────────────────────────────────────── */
.rec-strong-buy {
    background: linear-gradient(135deg, rgba(16,185,129,0.2), rgba(16,185,129,0.05));
    border: 2px solid rgba(16,185,129,0.5);
    border-radius: 16px;
    padding: 24px 32px;
    text-align: center;
}
.rec-moderate {
    background: linear-gradient(135deg, rgba(245,158,11,0.2), rgba(245,158,11,0.05));
    border: 2px solid rgba(245,158,11,0.5);
    border-radius: 16px;
    padding: 24px 32px;
    text-align: center;
}
.rec-avoid {
    background: linear-gradient(135deg, rgba(239,68,68,0.2), rgba(239,68,68,0.05));
    border: 2px solid rgba(239,68,68,0.5);
    border-radius: 16px;
    padding: 24px 32px;
    text-align: center;
}
.rec-text {
    font-size: 2rem;
    font-weight: 900;
    letter-spacing: 0.05em;
    margin: 0;
}
.rec-sub {
    color: #CBD5E1;
    font-size: 0.95rem;
    margin-top: 8px;
}

/* ── Info boxes ─────────────────────────────────────────────────────────── */
.info-box {
    background: rgba(30,41,59,0.7);
    border: 1px solid rgba(100,116,139,0.3);
    border-radius: 12px;
    padding: 16px 20px;
    margin: 12px 0;
}
.info-box-title {
    font-size: 0.8rem;
    color: #6366F1;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 8px;
}

/* ── Streamlit overrides ────────────────────────────────────────────────── */
div[data-testid="stMetricValue"] {
    font-size: 1.6rem !important;
    font-weight: 700 !important;
}
.stButton > button {
    background: linear-gradient(135deg, #6366F1, #8B5CF6);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    font-size: 1rem;
    padding: 12px 24px;
    transition: all 0.25s ease;
    width: 100%;
    letter-spacing: 0.03em;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #7C7FFF, #A78BFA);
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(99,102,241,0.4);
}
.stSelectbox > div, .stNumberInput > div, .stSlider > div {
    background: transparent !important;
}

/* ── Progress bar override ──────────────────────────────────────────────── */
.stProgress > div > div {
    background: linear-gradient(90deg, #6366F1, #8B5CF6) !important;
}

/* ── Tab styling ─────────────────────────────────────────────────────────── */
[data-baseweb="tab-list"] {
    gap: 4px;
    background: rgba(15,23,42,0.5) !important;
    border-radius: 10px;
    padding: 4px;
}
[data-baseweb="tab"] {
    border-radius: 8px !important;
    font-weight: 600 !important;
}

/* ── Spinner ─────────────────────────────────────────────────────────────── */
.stSpinner > div {
    border-top-color: #6366F1 !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SESSION-LEVEL MODEL CACHING
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_and_train_all_models():
    """
    Load synthetic datasets and train all ML models.
    Cached at session level — runs only ONCE per Streamlit session.
    """
    datasets = get_all_datasets()

    # ── Market Value (Random Forest) ────────────────────────────────────
    mv_model = MarketValuePredictor()
    mv_metrics = mv_model.train(datasets["property"])

    # ── Crime Safety ──────────────────────────────────────────────────
    crime_model = CrimeSafetyCalculator()
    crime_model.fit(datasets["crime"])

    # ── Flood Risk (Logistic Regression) ──────────────────────────────
    flood_model = FloodRiskEstimator()
    flood_metrics = flood_model.train(datasets["flood"])

    # ── Pollution ─────────────────────────────────────────────────────
    pollution_model = PollutionAnalyzer()
    pollution_model.fit(datasets["aqi"])

    # ── Infrastructure ────────────────────────────────────────────────
    infra_model = InfrastructureScorer()
    infra_model.fit(datasets["infrastructure"])

    # ── Growth Predictor ──────────────────────────────────────────────
    growth_model = GrowthPredictor()
    growth_model.fit(datasets["price_history"])

    return {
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
        },
        "datasets": datasets,
    }

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: CITY FLOOD PROFILE LOOKUP
# ─────────────────────────────────────────────────────────────────────────────

from data.generator import CITY_FLOOD

def get_city_flood_inputs(city: str) -> dict:
    """Return representative flood inputs for a city from the training distribution."""
    rain_mean, elev_mean = CITY_FLOOD[city]
    return {
        "rainfall_mm":      rain_mean,
        "elevation_m":      elev_mean,
        "flood_history":    1 if rain_mean > 1500 else 0,
        "drainage_quality": 6.0,
        "river_proximity":  8.0,
    }


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR — USER INPUTS
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 16px 0 24px;'>
        <div style='font-size:2.2rem;'>🏙️</div>
        <div style='font-size:1.1rem; font-weight:800;
                    background: linear-gradient(135deg, #6366F1, #8B5CF6);
                    -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>
            Property Analyzer
        </div>
        <div style='color:#64748B; font-size:0.75rem; margin-top:2px;'>AI Decision Support</div>
    </div>
    """, unsafe_allow_html=True)

    ana_mode = st.radio("🎯 Analysis Mode", ["Single Property", "Portfolio Comparison"], horizontal=True)

    if ana_mode == "Single Property":
        st.markdown('<div class="section-header">📍 Property Details</div>', unsafe_allow_html=True)
        city = st.selectbox("🌆 City", CITIES, index=0)
        area_options = [a for a, _ in CITY_AREAS[city]]
        area = st.selectbox("📌 Area / Locality", area_options)

        st.markdown('<div class="section-header">🏗️ Property Specs</div>', unsafe_allow_html=True)
        prop_type = st.selectbox("🏠 Property Type", ["Apartment", "Villa", "Plot"])
        size_sqft = st.number_input("📐 Size (sqft)", min_value=200, max_value=10000, value=1200, step=50)

        col_bed, col_age = st.columns(2)
        with col_bed:
            bedrooms = st.number_input("🛏 Bedrooms", min_value=0, max_value=8, value=2, step=1)
        with col_age:
            age_years = st.number_input("📅 Age (yrs)", min_value=0, max_value=50, value=3, step=1)

        st.markdown('<div class="section-header">💰 Budget</div>', unsafe_allow_html=True)
        budget_lakhs = st.number_input("💵 Budget (₹ Lakhs)", min_value=5.0, max_value=5000.0, value=120.0, step=5.0)
        budget_inr = budget_lakhs * 1e5
        
        props_to_analyze = [(city, area, prop_type, size_sqft, bedrooms, age_years, budget_inr, "Property")]

    else:
        st.markdown('<div class="section-header">📦 Portfolio Comparison</div>', unsafe_allow_html=True)
        p_tab1, p_tab2 = st.tabs(["🏠 Property A", "🏡 Property B"])
        
        with p_tab1:
            city_a = st.selectbox("🌆 City (A)", CITIES, index=0, key="city_a")
            area_a = st.selectbox("📌 Area (A)", [a for a, _ in CITY_AREAS[city_a]], key="area_a")
            type_a = st.selectbox("🏠 Type (A)", ["Apartment", "Villa", "Plot"], key="type_a")
            size_a = st.number_input("📐 Size (A)", 200, 10000, 1200, 50, key="size_a")
            budg_a = st.number_input("💵 Budget (A) ₹L", 5.0, 5000.0, 120.0, 5.0, key="budg_a")
            
        with p_tab2:
            city_b = st.selectbox("🌆 City (B)", CITIES, index=1, key="city_b")
            area_b = st.selectbox("📌 Area (B)", [a for a, _ in CITY_AREAS[city_b]], key="area_b")
            type_b = st.selectbox("🏠 Type (B)", ["Apartment", "Villa", "Plot"], key="type_b")
            size_b = st.number_input("📐 Size (B)", 200, 10000, 1500, 50, key="size_b")
            budg_b = st.number_input("💵 Budget (B) ₹L", 5.0, 5000.0, 150.0, 5.0, key="budg_b")

        props_to_analyze = [
            (city_a, area_a, type_a, size_a, 3, 2, budg_a * 1e5, "Property A"),
            (city_b, area_b, type_b, size_b, 3, 2, budg_b * 1e5, "Property B")
        ]

    st.markdown("---")
    analyze_btn = st.button("🔍 " + ("Compare Portfolio" if ana_mode != "Single Property" else "Analyze Property"), width='stretch')


# ─────────────────────────────────────────────────────────────────────────────
# CORE ANALYSIS PIPELINE (Refactored for reuse)
# ─────────────────────────────────────────────────────────────────────────────

def run_analysis_pipeline(city, area, prop_type, size_sqft, bedrooms, age_years, budget_inr):
    """Executes all 6 AI modules and the scoring engine for a single set of inputs."""
    # ── Market Value (Random Forest)
    prop_df = prepare_single_property(
        city=city, area=area, property_type=prop_type,
        size_sqft=size_sqft, bedrooms=bedrooms,
        age_years=age_years, budget=budget_inr,
    )
    predicted_price = models["market_value"].predict(prop_df)
    price_fairness_idx = models["market_value"].get_price_fairness_index(predicted_price, budget_inr)

    # ── Crime Safety
    safety_score = models["crime"].get_safety_score(city, area)
    safety_label = models["crime"].interpret_score(safety_score)

    # ── Flood Risk (Logistic Regression)
    flood_inputs = get_city_flood_inputs(city)
    flood_risk_pct = models["flood"].predict_flood_probability(**flood_inputs)
    flood_label = models["flood"].interpret_probability(flood_risk_pct)

    # ── Pollution
    pollution_result = models["pollution"].analyze(city, area)

    # ── Infrastructure
    infra_result = models["infrastructure"].compute_accessibility(city, area)
    accessibility = infra_result["accessibility_index"]
    infra_label = models["infrastructure"].interpret_score(accessibility)

    # ── Growth Forecast
    forecast = models["growth"].forecast(city, area)
    appreciation_pct = forecast["appreciation_pct"]
    cagr_5y = forecast["cagr_5y"]

    # ── Investment Scoring
    engine = InvestmentScoringEngine()
    inp = ScoringInputs(
        appreciation_pct=appreciation_pct,
        safety_score=safety_score,
        accessibility_score=accessibility,
        price_fairness=price_fairness_idx,
        flood_risk_pct=flood_risk_pct,
        pollution_risk=pollution_result["risk_numeric"],
    )
    result = engine.compute(inp)
    sens_data = engine.sensitivity_analysis(inp)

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
        "score_result": result,
        "sensitivity": sens_data,
        "details": {
            "city": city, "area": area, "type": prop_type,
            "size": size_sqft, "bhk": bedrooms, "age": age_years,
            "budget_inr": budget_inr
        }
    }

st.markdown("---")

    st.markdown("""
    <div style='margin-top:24px; padding: 14px; background: rgba(99,102,241,0.08);
                border-radius: 10px; border: 1px solid rgba(99,102,241,0.2);'>
        <div style='font-size:0.7rem; color:#6366F1; font-weight:700;
                    text-transform:uppercase; letter-spacing:0.08em;'>About</div>
        <div style='font-size:0.78rem; color:#94A3B8; margin-top:6px; line-height:1.6;'>
            AI-powered decision support for Indian real estate investors.
            Combines Random Forest, Logistic Regression, and multi-factor
            scoring to deliver actionable investment insights.
        </div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN CONTENT
# ─────────────────────────────────────────────────────────────────────────────

# Hero Header
st.markdown("""
<div class="hero-header">
    <p class="hero-title">AI Property Risk & Future Growth Analyzer</p>
    <p class="hero-subtitle">
        Production-grade AI decision support system for Indian real estate investors.
        Powered by Random Forest · Logistic Regression · Multi-Factor Investment Scoring
    </p>
</div>
""", unsafe_allow_html=True)

# ── Load models ──────────────────────────────────────────────────────────────
with st.spinner("⚙️ Initializing AI models — this takes ~10 seconds on first load..."):
    app_state = load_and_train_all_models()

models   = app_state["models"]
metrics  = app_state["metrics"]
datasets = app_state["datasets"]

# Show model status
col_s1, col_s2, col_s3 = st.columns(3)
with col_s1:
    r2 = metrics["market_value"]["r2_score"]
    st.success(f"✅ Random Forest trained  |  R² = {r2:.4f}")
with col_s2:
    auc = metrics["flood"]["roc_auc"]
    st.success(f"✅ Logistic Regression trained  |  AUC = {auc:.4f}")
with col_s3:
    st.success("✅ All 6 AI modules ready")

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# ANALYSIS SECTION (triggered by button)
# ─────────────────────────────────────────────────────────────────────────────

if analyze_btn:
    progress_bar = st.progress(0, text="🔄 Running AI analysis pipelines...")
    results_list = []
    
    for i, p in enumerate(props_to_analyze):
        city, area, p_type, size, bhk, age, budget, label = p
        progress_bar.progress(int((i/len(props_to_analyze))*100) + 10, f"⏳ Analyzing {label}...")
        res = run_analysis_pipeline(city, area, p_type, size, bhk, age, budget)
        res["label"] = label
        results_list.append(res)
        
    progress_bar.progress(100, "✅ Portfolio analysis complete!")
    time.sleep(0.5)
    progress_bar.empty()

    if ana_mode == "Portfolio Comparison":
        # ─────────────────────────────────────────────────────────────────────
        # COMPARISON DASHBOARD
        # ─────────────────────────────────────────────────────────────────────
        st.markdown("## ⚖️ Portfolio Comparison Leaderboard")
        
        # Sort results by investment score
        leaderboard = sorted(results_list, key=lambda x: x["score_result"].investment_score, reverse=True)
        winner = leaderboard[0]
        
        # Hero Winner Card
        st.markdown(f"""
        <div class="rec-strong-buy" style="margin-bottom:32px;">
            <p style="font-size:1.1rem; color:#10B981; font-weight:700; text-transform:uppercase;">🥇 Top Recommendation</p>
            <p class="rec-text">{winner['label']}: {winner['details']['area']}, {winner['details']['city']}</p>
            <p style="font-size:1.2rem; color:#E2E8F0;">Investment Score: <b>{winner['score_result'].investment_score}/10</b> ({winner['score_result'].recommendation})</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Side-by-Side KPI Grid
        kpi_cols = st.columns(len(results_list))
        for idx, res in enumerate(results_list):
            with kpi_cols[idx]:
                st.markdown(f"### {res['label']}")
                price_l = res['price'] / 1e5
                st.markdown(metric_card("Inv. Score", f"{res['score_result'].investment_score}/10", res['score_result'].recommendation, "💎"), True)
                st.markdown(metric_card("Market Value", f"₹{price_l:.1f}L", f"Budget: ₹{res['details']['budget_inr']/1e5:.0f}L", "💰"), True)
                st.markdown(metric_card("5yr Growth", f"+{res['forecast']['appreciation_pct']:.1f}%", f"CAGR: {res['forecast']['cagr_5y']:.1f}%", "📈"), True)
                st.markdown(metric_card("Safety", f"{res['safety_score']:.1f}/10", res['safety_label'], "🛡️"), True)

        # Comparative Bar Chart
        st.markdown("### 🕸️ Factor Comparison")
        comp_data = []
        for res in results_list:
            comp_data.append({
                "Property": res["label"],
                "Score": res["score_result"].investment_score,
                "Growth": min(10, res["forecast"]["appreciation_pct"] / 8),
                "Safety": res["safety_score"],
                "Fairness": res["pfi"],
                "Infra": res["accessibility"],
                "Flood Safety": 10 - res["flood_risk_pct"] / 10
            })
        
        df_comp = pd.DataFrame(comp_data).melt(id_vars="Property", var_name="Factor", value_name="Value")
        fig_comp = px.bar(df_comp, x="Factor", y="Value", color="Property", barmode="group",
                         color_discrete_sequence=["#6366F1", "#8B5CF6"],
                         template="plotly_dark")
        fig_comp.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_comp, width='stretch')

    else:
        # ─────────────────────────────────────────────────────────────────────
        # SINGLE PROPERTY DASHBOARD (Rest of the existing UI)
        # ─────────────────────────────────────────────────────────────────────
        res = results_list[0]
        # Map variables back to keep existing code working
        predicted_price = res["price"]
        price_fairness_idx = res["pfi"]
        safety_score = res["safety_score"]
        safety_label = res["safety_label"]
        flood_risk_pct = res["flood_risk_pct"]
        flood_label = res["flood_label"]
        pollution_result = res["pollution"]
        accessibility = res["accessibility"]
        infra_label = res["infra_label"]
        infra_result = res["infra_result"]
        forecast = res["forecast"]
        cagr_5y = res["forecast"]["cagr_5y"]
        appreciation_pct = res["forecast"]["appreciation_pct"]
        result = res["score_result"]
        sens_data = res["sensitivity"]
        flood_inputs = get_city_flood_inputs(res["details"]["city"])

    # ─────────────────────────────────────────────────────────────────────
    # DASHBOARD OUTPUT
    # ─────────────────────────────────────────────────────────────────────

    st.markdown("## 📊 Analysis Results")
    st.markdown(f"**{prop_type}** · {size_sqft:,} sqft · {bedrooms} BHK · {age_years}yrs old"
                f" · {area}, {city}")

    # ────────────────────────────── TOP KPI ROW ──────────────────────────
    kc1, kc2, kc3, kc4, kc5 = st.columns(5)

    def metric_card(title, value, sub, icon=""):
        return f"""
        <div class="metric-card">
            <div class="metric-label">{icon} {title}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>"""

    with kc1:
        price_cr = predicted_price / 1e7
        price_l  = predicted_price / 1e5
        price_str = f"₹{price_cr:.2f}Cr" if price_cr >= 1 else f"₹{price_l:.1f}L"
        st.markdown(metric_card("Market Value", price_str,
            f"Budget: ₹{budget_lakhs:.0f}L | PFI: {price_fairness_idx:.1f}/10"), True)

    with kc2:
        st.markdown(metric_card("Safety Score", f"{safety_score:.1f}/10",
            safety_label.replace("🟢","").replace("🟡","").replace("🟠","").replace("🔴","").strip()), True)

    with kc3:
        st.markdown(metric_card("Flood Risk", f"{flood_risk_pct:.1f}%",
            flood_label.replace("🟢","").replace("🟡","").replace("🟠","").replace("🔴","").strip()), True)

    with kc4:
        st.markdown(metric_card("Air Quality", f"AQI {pollution_result['aqi']:.0f}",
            pollution_result["risk_label"]), True)

    with kc5:
        st.markdown(metric_card("Accessibility", f"{accessibility:.1f}/10",
            infra_label.replace("🟢","").replace("🟡","").replace("🟠","").replace("🔴","").strip()), True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ──────────────────────── INVESTMENT SCORE + RECOMMENDATION ──────────
    score_col, rec_col = st.columns([1, 1])

    with score_col:
        st.plotly_chart(
            plot_investment_gauge(result.investment_score, result.recommendation),
            width='stretch', config={"displayModeBar": False}
        )

    with rec_col:
        rec = result.recommendation
        css_cls = ("rec-strong-buy" if rec == "STRONG BUY"
                   else "rec-moderate" if rec == "MODERATE RISK"
                   else "rec-avoid")
        rec_color = ("#10B981" if rec == "STRONG BUY"
                     else "#F59E0B" if rec == "MODERATE RISK" else "#EF4444")

        st.markdown(f"""
        <div class="{css_cls}" style="margin-top:32px;">
            <p style="font-size:2.5rem; margin:0;">{result.recommendation_emoji}</p>
            <p class="rec-text" style="color:{rec_color};">{rec}</p>
            <p style="font-size:1.3rem; font-weight:700; color:#E2E8F0; margin:8px 0;">
                Investment Grade: {result.investment_grade} &nbsp;|&nbsp;
                Confidence: {result.confidence_level}
            </p>
            <hr style="border-color:rgba(255,255,255,0.1); margin:16px 0;">
            <p class="rec-sub">{result.summary}</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ──────────────────────────── TABS ───────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Growth Forecast",
        "🕸️ Risk Radar",
        "🌲 ML Model Details",
        "🏙️ Infrastructure",
        "📋 Full Report",
    ])

    # ── Tab 1: Growth ─────────────────────────────────────────────────────
    with tab1:
        st.plotly_chart(plot_growth_forecast(forecast),
                        width='stretch', config={"displayModeBar": False})

        g1, g2, g3 = st.columns(3)
        g1.metric("5-Year CAGR",         f"{cagr_5y:.2f}%")
        g2.metric("Total Appreciation",  f"{appreciation_pct:.1f}%")
        g3.metric("Price/sqft (2024)",   f"₹{forecast['history_prices'][-1]:,.0f}")

        yr_data = {
            "Year": forecast["forecast_years"],
            "Forecasted Price/sqft (₹)": forecast["forecast_prices"],
            "Lower Bound": forecast["forecast_lower"],
            "Upper Bound": forecast["forecast_upper"],
        }
        st.dataframe(
            pd.DataFrame(yr_data).set_index("Year"),
            width='stretch',
        )

    # ── Tab 2: Radar ──────────────────────────────────────────────────────
    with tab2:
        radar_scores = {
            "Market\nFairness": price_fairness_idx,
            "Crime\nSafety":    safety_score,
            "Accessibility":    accessibility,
            "Growth\nPotential":min(10, appreciation_pct / 8),
            "Flood\nSafety":    10 - flood_risk_pct / 10,
            "Air\nQuality":     10 - pollution_result["risk_numeric"],
        }

        r_col1, r_col2 = st.columns([1.2, 1])
        with r_col1:
            st.plotly_chart(plot_radar_chart(radar_scores),
                            width='stretch', config={"displayModeBar": False})
        with r_col2:
            st.markdown('<div class="section-header">📊 Score Breakdown</div>', True)
            for label, score in radar_scores.items():
                clean_label = label.replace("\n", " ")
                color = "#10B981" if score >= 7 else "#F59E0B" if score >= 4 else "#EF4444"
                pct   = int(score / 10 * 100)
                st.markdown(f"""
                <div style="margin-bottom:12px;">
                    <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
                        <span style="color:#CBD5E1; font-size:0.85rem;">{clean_label}</span>
                        <span style="color:{color}; font-weight:700;">{score:.1f}/10</span>
                    </div>
                    <div style="background:#1E293B; border-radius:6px; height:8px;">
                        <div style="background:{color}; width:{pct}%; height:8px;
                                    border-radius:6px; transition:width 0.5s;"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.plotly_chart(plot_sensitivity(sens_data),
                        width='stretch', config={"displayModeBar": False})

    # ── Tab 3: ML Model Details ───────────────────────────────────────────
    with tab3:
        m_col1, m_col2 = st.columns(2)

        with m_col1:
            st.markdown('<div class="section-header">🌲 Random Forest — Market Value</div>', True)
            st.plotly_chart(plot_model_metrics(metrics["market_value"]),
                            width='stretch', config={"displayModeBar": False})

            mv_m = metrics["market_value"]
            mc1, mc2 = st.columns(2)
            mc1.metric("R² Score", f"{mv_m['r2_score']:.4f}", "Higher is better")
            mc2.metric("MAE", f"₹{mv_m['mae_inr']/1e5:.2f}L", "Lower is better")
            mc1.metric("MAPE", f"{mv_m['mape_pct']:.2f}%")
            mc2.metric("Training Samples", f"{mv_m['train_samples']:,}")

        with m_col2:
            st.markdown('<div class="section-header">🌊 Logistic Regression — Flood Risk</div>', True)
            fl_m = metrics["flood"]
            fc1, fc2 = st.columns(2)
            fc1.metric("ROC-AUC", f"{fl_m['roc_auc']:.4f}")
            fc2.metric("F1 Score", f"{fl_m['f1_score']:.4f}")
            fc1.metric("Precision", f"{fl_m['precision']:.4f}")
            fc2.metric("Recall", f"{fl_m['recall']:.4f}")

            st.markdown(models["flood"].algorithm_explanation(), unsafe_allow_html=True)

            st.markdown('<div class="section-header">📊 LR Coefficients</div>', True)
            coef_df = models["flood"].coefficients_.reset_index()
            coef_df.columns = ["Feature", "Coefficient"]
            coef_df["Direction"] = coef_df["Coefficient"].apply(
                lambda x: "↑ Increases Risk" if x > 0 else "↓ Decreases Risk"
            )
            st.dataframe(coef_df.set_index("Feature"), width='stretch')

        st.markdown("<br>", unsafe_allow_html=True)
        st.plotly_chart(
            plot_feature_importance(models["market_value"].importance_),
            width='stretch', config={"displayModeBar": False}
        )

    # ── Tab 4: Infrastructure ─────────────────────────────────────────────
    with tab4:
        i_col1, i_col2 = st.columns([1.2, 1])

        with i_col1:
            st.plotly_chart(
                plot_infra_scores(infra_result["sub_scores"]),
                width='stretch', config={"displayModeBar": False}
            )

        with i_col2:
            st.markdown('<div class="section-header">🏙️ Raw Infrastructure Data</div>', True)
            raw = infra_result["raw_data"]
            infra_table = {
                "Metric": ["Schools (3km)", "Hospitals (3km)", "Metro Distance",
                           "Bus Routes", "Markets (3km)", "Park Distance"],
                "Value":  [
                    f"{raw['schools']} schools",
                    f"{raw['hospitals']} hospitals",
                    f"{raw['metro_km']:.1f} km",
                    f"{raw['bus_routes']} routes",
                    f"{raw['markets']} markets",
                    f"{raw['park_km']:.1f} km",
                ],
                "Score": [
                    f"{infra_result['sub_scores']['school_score']:.1f}/10",
                    f"{infra_result['sub_scores']['hospital_score']:.1f}/10",
                    f"{infra_result['sub_scores']['metro_score']:.1f}/10",
                    f"{infra_result['sub_scores']['bus_score']:.1f}/10",
                    f"{infra_result['sub_scores']['market_score']:.1f}/10",
                    f"{infra_result['sub_scores']['park_score']:.1f}/10",
                ],
            }
            st.dataframe(pd.DataFrame(infra_table).set_index("Metric"),
                         width='stretch')

            st.markdown(f"""
            <div class="info-box">
                <div class="info-box-title">Accessibility Index</div>
                <span style='font-size:2rem; font-weight:800; color:#6366F1;'>
                    {accessibility:.1f}/10
                </span>
                <span style='color:#94A3B8; font-size:0.9rem;'> — {infra_label}</span>
            </div>
            """, True)

        # Pollution details
        st.markdown('<div class="section-header">💨 Pollution Analysis</div>', True)
        p1, p2, p3 = st.columns(3)
        p1.metric("AQI", f"{pollution_result['aqi']:.0f}", pollution_result["category"])
        p2.metric("Risk Level", pollution_result["risk_label"])
        p3.metric("Risk Score", f"{pollution_result['risk_numeric']:.1f}/10",
                  "Lower is better")

        st.markdown('<div class="info-box-title">Health Recommendations</div>', True)
        for tip in pollution_result["health_tips"]:
            st.markdown(f"• {tip}")

    # ── Tab 5: Full Report ────────────────────────────────────────────────
    with tab5:
        st.markdown(f"""
## 📋 Investment Analysis Report
**Property:** {prop_type}, {size_sqft:,} sqft, {bedrooms}BHK, {age_years} years old  
**Location:** {area}, {city}  
**User Budget:** ₹{budget_lakhs:.0f} Lakhs  

---

### 1. Fair Market Value
| Metric | Value |
|--------|-------|
| Predicted Market Price | ₹{predicted_price/1e5:.2f} Lakhs |
| User Budget | ₹{budget_lakhs:.2f} Lakhs |
| Price Fairness Index | {price_fairness_idx:.2f}/10 |
| Verdict | {"✅ Within budget" if predicted_price <= budget_inr else "⚠️ Over budget by ₹" + f"{(predicted_price-budget_inr)/1e5:.1f}L"} |

### 2. Crime Safety
| Metric | Value |
|--------|-------|
| Safety Score | {safety_score:.2f}/10 |
| Classification | {safety_label} |

### 3. Flood Risk
| Metric | Value |
|--------|-------|
| Flood Probability | {flood_risk_pct:.2f}% |
| Classification | {flood_label} |
| Rainfall (mm/yr) | {flood_inputs['rainfall_mm']:,.0f} |
| Elevation (m) | {flood_inputs['elevation_m']:.0f} |

### 4. Pollution
| Metric | Value |
|--------|-------|
| AQI | {pollution_result['aqi']:.1f} |
| Category | {pollution_result['category']} |
| Risk | {pollution_result['risk_label']} |
| Risk Score | {pollution_result['risk_numeric']:.1f}/10 |

### 5. Infrastructure
| Facility | Raw | Score |
|----------|-----|-------|
| Schools (3km) | {infra_result['raw_data']['schools']} | {infra_result['sub_scores']['school_score']:.1f}/10 |
| Hospitals (3km) | {infra_result['raw_data']['hospitals']} | {infra_result['sub_scores']['hospital_score']:.1f}/10 |
| Metro Distance | {infra_result['raw_data']['metro_km']:.1f} km | {infra_result['sub_scores']['metro_score']:.1f}/10 |
| Bus Routes | {infra_result['raw_data']['bus_routes']} | {infra_result['sub_scores']['bus_score']:.1f}/10 |
| **Total Accessibility** | | **{accessibility:.2f}/10** |

### 6. Growth Forecast (2025–2029)
| Year | Price/sqft (₹) |
|------|----------------|
""" + "\n".join(
    f"| {yr} | ₹{price:,.0f} |"
    for yr, price in zip(forecast["forecast_years"], forecast["forecast_prices"])
) + f"""

**5-Year CAGR:** {cagr_5y:.2f}%  
**Total Appreciation:** {appreciation_pct:.1f}%

---

### 7. Investment Scoring
| Component | Weight | Normalized Input | Contribution |
|-----------|--------|-----------------|--------------|
| Appreciation | 30% | {min(10, appreciation_pct/8):.2f}/10 | {result.components['appreciation']:.4f} |
| Safety Score | 20% | {safety_score:.2f}/10 | {result.components['safety']:.4f} |
| Accessibility | 15% | {accessibility:.2f}/10 | {result.components['accessibility']:.4f} |
| Price Fairness | 15% | {price_fairness_idx:.2f}/10 | {result.components['price_fairness']:.4f} |
| Flood Risk | −10% | {flood_risk_pct/10:.2f}/10 | {result.components['flood_risk']:.4f} |
| Pollution | −10% | {pollution_result['risk_numeric']:.2f}/10 | {result.components['pollution_risk']:.4f} |
| **TOTAL** | | | **{result.investment_score:.2f}/10** |

---

## 🏁 Final Verdict

> **{result.recommendation_emoji} {result.recommendation}** · Grade: **{result.investment_grade}** · Confidence: **{result.confidence_level}**

{result.summary}
""", unsafe_allow_html=False)

        # Download report as markdown
        full_report_text = f"""AI Property Risk & Future Growth Analyzer
==========================================
Property: {prop_type}, {size_sqft} sqft, {bedrooms}BHK
Location: {area}, {city}
Budget: ₹{budget_lakhs:.0f}L

RESULTS
-------
Market Value     : ₹{predicted_price/1e5:.2f}L
Safety Score     : {safety_score:.2f}/10
Flood Risk       : {flood_risk_pct:.1f}%
AQI              : {pollution_result['aqi']:.0f} ({pollution_result['category']})
Accessibility    : {accessibility:.2f}/10
5-Yr CAGR        : {cagr_5y:.2f}%
Investment Score : {result.investment_score:.2f}/10
Recommendation   : {result.recommendation}
"""
        st.download_button(
            "⬇️ Download Report (.txt)",
            data=full_report_text,
            file_name=f"property_report_{city}_{area}.txt",
            mime="text/plain",
        )

# ─────────────────────────────────────────────────────────────────────────────
# DEFAULT STATE (before analysis)
# ─────────────────────────────────────────────────────────────────────────────

else:
    st.markdown("""
    <div style='text-align:center; padding: 60px 20px;'>
        <div style='font-size:4rem; margin-bottom:16px;'>🏗️</div>
        <h2 style='color:#E2E8F0; font-size:1.6rem; font-weight:700;'>
            Ready to Analyze Your Property
        </h2>
        <p style='color:#64748B; font-size:1rem; max-width:520px; margin:12px auto 0;'>
            Fill in the property details in the sidebar and click 
            <strong style='color:#6366F1;'>Analyze Property</strong> 
            to get a comprehensive AI-powered investment report.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Feature Preview Cards
    fc1, fc2, fc3 = st.columns(3)
    features = [
        ("🌲", "Random Forest Regressor",
         "Predicts fair market value with feature importance analysis and evaluation metrics (R², MAE)."),
        ("🌊", "Logistic Regression",
         "Estimates flood risk probability using rainfall, elevation, and historical flood data."),
        ("📈", "Growth Forecasting",
         "Polynomial regression on 10-year historical data to generate 5-year price predictions with confidence bands."),
    ]
    for col, (icon, title, desc) in zip([fc1, fc2, fc3], features):
        col.markdown(f"""
        <div class="metric-card" style="text-align:left; padding:24px;">
            <div style="font-size:2rem; margin-bottom:12px;">{icon}</div>
            <div style="font-size:1rem; font-weight:700; color:#E2E8F0; margin-bottom:8px;">{title}</div>
            <div style="font-size:0.85rem; color:#94A3B8; line-height:1.6;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Documentation Section ─────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("📖 Project Documentation — Architecture, Algorithms & Scope", expanded=False):
        st.markdown("""
## Abstract
The **AI Property Risk & Future Growth Analyzer** is a production-grade decision support
system for Indian real estate investors. It integrates multiple machine learning models with
a weighted investment scoring engine to deliver comprehensive, actionable property analysis
covering price prediction, safety, environmental risk, infrastructure, and investment potential.

## Problem Statement
Indian real estate investment decisions are traditionally made heuristically, without leveraging
structured data across multiple risk dimensions. Investors lack an integrated tool to simultaneously
evaluate market value accuracy, area-level safety, environmental risks (flood, pollution), civic
infrastructure, and long-term appreciation potential — resulting in suboptimal investment outcomes.

## Architecture
```
User Input (Streamlit UI)
         │
         ▼
┌─────────────────────────────────────────────────────┐
│              Data Layer (Synthetic Generator)        │
│   Property Dataset · Crime · Flood · AQI · Infra    │
└─────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────┐
│              Preprocessing Layer                    │
│   Feature Engineering · Encoding · Scaling          │
└─────────────────────────────────────────────────────┘
         │
         ├──→ Random Forest Regressor   → Market Value
         ├──→ Logistic Regression       → Flood Risk %
         ├──→ Lookup + MinMaxScaler     → Safety Score
         ├──→ AQI Breakpoint Rules      → Pollution Risk
         ├──→ Weighted Distance Scoring → Accessibility
         └──→ Polynomial Regression     → 5-Yr Growth
                   │
                   ▼
        Investment Scoring Engine
         (Weighted formula → 0–10 score)
                   │
                   ▼
        Streamlit Dashboard (Plotly charts)
```

## Algorithm Details
| Module | Algorithm | Justification |
|--------|-----------|---------------|
| Market Value | Random Forest | Non-linear, handles mixed types, built-in importance |
| Flood Risk | Logistic Regression | Probabilistic binary classification; interpretable |
| Growth | Polynomial Ridge Regression | Captures trend in limited time-series data |
| Safety | Normalized Lookup | Crime data is already a direct measurable index |
| Pollution | Rule-based AQI | CPCB defines deterministic cutoffs; no re-learning needed |
| Infrastructure | Weighted Multi-dim | Multiple independent dimensions → composite index |

## Investment Scoring Engine
```
Score = 0.30×Appreciation + 0.20×Safety + 0.15×Accessibility
      + 0.15×PriceFairness − 0.10×FloodRisk − 0.10×PollutionRisk
(normalized to 0–10)

Thresholds:
  ≥ 7.5  →  STRONG BUY
  ≥ 5.5  →  MODERATE RISK
  < 5.5  →  AVOID
```

## Future Scope
- **Real Data Integration**: Connect to RERA databases, MagicBricks API, CPCB AQI API, NCRB crime data
- **LSTM for Growth**: Replace polynomial regression with LSTM for longer time-series accuracy
- **Satellite Imagery**: Use CNN on satellite images for neighborhood quality estimation
- **NLP Sentiment**: Analyze local news/social media for area perception scoring
- **Geospatial Maps**: Integrate Folium/Google Maps for visual heatmap display
- **Portfolio Mode**: Compare multiple properties simultaneously
- **WhatsApp/Email Reports**: Automated report delivery to investors
- **Government Data Pipelines**: Auto-update from smart city data portals (data.gov.in)
        """)
