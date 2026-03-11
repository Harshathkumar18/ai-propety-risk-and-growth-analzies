"""
=============================================================================
MODULE: VISUALIZATION
=============================================================================
All Plotly chart generation functions used by the Streamlit UI.
Charts are styled with a consistent dark theme (surface=#0F172A) and
the project color palette.
=============================================================================
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


# ─────────────────────────────────────────────────────────────────────────────
# THEME CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

THEME = {
    "bg":       "#0F172A",
    "surface":  "#1E293B",
    "border":   "#334155",
    "text":     "#F1F5F9",
    "subtext":  "#94A3B8",
    "primary":  "#6366F1",   # Indigo
    "success":  "#10B981",   # Emerald
    "warning":  "#F59E0B",   # Amber
    "danger":   "#EF4444",   # Red
    "accent":   "#8B5CF6",   # Violet
    "cyan":     "#06B6D4",
    "grid":     "rgba(100,116,139,0.15)",
}

LAYOUT_DEFAULTS = dict(
    paper_bgcolor=THEME["bg"],
    plot_bgcolor =THEME["surface"],
    font         =dict(family="Inter, sans-serif", color=THEME["text"], size=13),
    xaxis        =dict(gridcolor=THEME["grid"], zerolinecolor=THEME["grid"]),
    yaxis        =dict(gridcolor=THEME["grid"], zerolinecolor=THEME["grid"]),
    margin       =dict(l=40, r=30, t=50, b=40),
    legend       =dict(bgcolor="rgba(0,0,0,0)", bordercolor=THEME["border"]),
)


def _apply_theme(fig: go.Figure, title: str = "") -> go.Figure:
    fig.update_layout(title=dict(text=title, font=dict(size=16, color=THEME["text"])),
                      **LAYOUT_DEFAULTS)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 1. FEATURE IMPORTANCE BAR CHART
# ─────────────────────────────────────────────────────────────────────────────

def plot_feature_importance(importance_series: pd.Series, top_n: int = 12) -> go.Figure:
    """Horizontal bar chart of Random Forest feature importances."""
    top = importance_series.head(top_n).sort_values()

    colors = [THEME["primary"] if i < len(top) - 3 else THEME["accent"]
              for i in range(len(top))]

    fig = go.Figure(go.Bar(
        x=top.values,
        y=top.index,
        orientation="h",
        marker=dict(color=colors, line=dict(color=THEME["border"], width=0.5)),
        text=[f"{v:.3f}" for v in top.values],
        textposition="outside",
        textfont=dict(size=11, color=THEME["subtext"]),
    ))

    fig.update_layout(
        xaxis_title="Feature Importance",
        yaxis_title="",
        height=420,
    )
    return _apply_theme(fig, "🌲 Random Forest — Feature Importance")


# ─────────────────────────────────────────────────────────────────────────────
# 2. 5-YEAR GROWTH FORECAST CHART
# ─────────────────────────────────────────────────────────────────────────────

def plot_growth_forecast(forecast_data: dict) -> go.Figure:
    """
    Area + line chart showing historical price trend and 5-year forecast
    with confidence bands.
    """
    hist_years  = forecast_data["history_years"]
    hist_prices = [p / 1000 for p in forecast_data["history_prices"]]   # → ₹K/sqft
    fc_years    = forecast_data["forecast_years"]
    fc_prices   = [p / 1000 for p in forecast_data["forecast_prices"]]
    fc_lower    = [p / 1000 for p in forecast_data["forecast_lower"]]
    fc_upper    = [p / 1000 for p in forecast_data["forecast_upper"]]

    all_years  = hist_years + fc_years

    fig = go.Figure()

    # Confidence band (upper)
    fig.add_trace(go.Scatter(
        x=fc_years, y=fc_upper,
        mode="lines", line=dict(width=0),
        showlegend=False, name="Upper CI",
        fillcolor="rgba(99,102,241,0.15)",
        fill="tonexty" if fc_lower else None,
    ))

    # Confidence band (lower)
    fig.add_trace(go.Scatter(
        x=fc_years, y=fc_lower,
        mode="lines", line=dict(width=0),
        name="Confidence Band",
        fill="tozeroy",
        fillcolor="rgba(99,102,241,0.10)",
    ))

    # Historical prices
    fig.add_trace(go.Scatter(
        x=hist_years, y=hist_prices,
        mode="lines+markers",
        name="Historical Price",
        line=dict(color=THEME["cyan"], width=3),
        marker=dict(size=7, color=THEME["cyan"], symbol="circle",
                    line=dict(color=THEME["bg"], width=2)),
    ))

    # Forecast prices
    fig.add_trace(go.Scatter(
        x=fc_years, y=fc_prices,
        mode="lines+markers",
        name="Forecasted Price",
        line=dict(color=THEME["primary"], width=3, dash="dash"),
        marker=dict(size=9, color=THEME["primary"], symbol="diamond",
                    line=dict(color=THEME["bg"], width=2)),
        text=[f"₹{p:.1f}K" for p in fc_prices],
        textposition="top center",
        textfont=dict(size=11, color=THEME["primary"]),
    ))

    # Divider line (present)
    fig.add_vline(x=2024.5, line=dict(color=THEME["warning"], width=1.5, dash="dot"),
                  annotation_text="Now", annotation_font_color=THEME["warning"])

    cagr = forecast_data.get("cagr_5y", 0)
    appr = forecast_data.get("appreciation_pct", 0)

    fig.update_layout(
        xaxis_title="Year",
        yaxis_title="Price (₹ × 1,000 / sqft)",
        height=430,
        hovermode="x unified",
    )
    return _apply_theme(
        fig,
        f"📈 5-Year Growth Forecast  |  CAGR: {cagr:.1f}%  |  Total appreciation: {appr:.1f}%"
    )


# ─────────────────────────────────────────────────────────────────────────────
# 3. INVESTMENT SCORE GAUGE
# ─────────────────────────────────────────────────────────────────────────────

def plot_investment_gauge(score: float, recommendation: str) -> go.Figure:
    """Speedometer gauge chart for the final investment score."""
    color = (THEME["success"] if score >= 7.5
             else THEME["warning"] if score >= 5.5
             else THEME["danger"])

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score,
        number=dict(suffix="/10", font=dict(size=48, color=color)),
        delta=dict(reference=5.0, increasing=dict(color=THEME["success"]),
                   decreasing=dict(color=THEME["danger"])),
        gauge=dict(
            axis=dict(range=[0, 10], tickfont=dict(color=THEME["subtext"]),
                      tickwidth=1, tickcolor=THEME["border"]),
            bar=dict(color=color, thickness=0.25),
            bgcolor=THEME["surface"],
            borderwidth=2,
            bordercolor=THEME["border"],
            steps=[
                dict(range=[0, 5.5],  color="rgba(239,68,68,0.15)"),
                dict(range=[5.5, 7.5],color="rgba(245,158,11,0.15)"),
                dict(range=[7.5, 10], color="rgba(16,185,129,0.15)"),
            ],
            threshold=dict(
                line=dict(color=THEME["text"], width=3),
                thickness=0.8, value=score,
            ),
        ),
        title=dict(text=f"Investment Score<br><span style='font-size:14px;color:{color}'>"
                        f"{recommendation}</span>",
                   font=dict(size=16, color=THEME["text"])),
    ))

    fig.update_layout(height=300, paper_bgcolor=THEME["bg"],
                      font=dict(color=THEME["text"]))
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 4. RADAR CHART (Component Breakdown)
# ─────────────────────────────────────────────────────────────────────────────

def plot_radar_chart(scores: dict) -> go.Figure:
    """
    Radar / spider chart showing all score dimensions.
    scores: {label: value(0–10)}
    """
    labels = list(scores.keys())
    values = list(scores.values())
    # Close the polygon
    labels += [labels[0]]
    values += [values[0]]

    fig = go.Figure(go.Scatterpolar(
        r=values,
        theta=labels,
        fill="toself",
        fillcolor="rgba(99,102,241,0.20)",
        line=dict(color=THEME["primary"], width=2.5),
        marker=dict(size=8, color=THEME["primary"]),
    ))

    fig.update_layout(
        polar=dict(
            bgcolor=THEME["surface"],
            radialaxis=dict(
                visible=True, range=[0, 10],
                gridcolor=THEME["grid"],
                linecolor=THEME["grid"],
                tickfont=dict(color=THEME["subtext"], size=10),
                tickvals=[2, 4, 6, 8, 10],
            ),
            angularaxis=dict(
                gridcolor=THEME["grid"],
                linecolor=THEME["grid"],
                tickfont=dict(color=THEME["text"], size=12),
            ),
        ),
        showlegend=False,
        height=380,
    )
    return _apply_theme(fig, "🕸️ Multi-Dimensional Risk & Score Radar")


# ─────────────────────────────────────────────────────────────────────────────
# 5. INFRASTRUCTURE SUB-SCORE BAR CHART
# ─────────────────────────────────────────────────────────────────────────────

def plot_infra_scores(sub_scores: dict) -> go.Figure:
    """Horizontal bar chart of infrastructure sub-scores."""
    labels = {
        "school_score":   "🏫 Schools",
        "hospital_score": "🏥 Hospitals",
        "metro_score":    "🚇 Metro Proximity",
        "bus_score":      "🚌 Bus Routes",
        "market_score":   "🛒 Markets",
        "park_score":     "🌳 Parks",
    }
    names  = [labels.get(k, k) for k in sub_scores]
    values = list(sub_scores.values())

    colors = [
        THEME["success"] if v >= 7 else THEME["warning"] if v >= 4 else THEME["danger"]
        for v in values
    ]

    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h",
        marker=dict(color=colors, line=dict(color=THEME["border"], width=0.5)),
        text=[f"{v:.1f}/10" for v in values],
        textposition="inside", textfont=dict(size=12, color="#fff"),
    ))

    fig.update_layout(
        xaxis=dict(range=[0, 10], title="Score"),
        yaxis_title="",
        height=300,
    )
    return _apply_theme(fig, "🏙️ Infrastructure & Accessibility Breakdown")


# ─────────────────────────────────────────────────────────────────────────────
# 6. SENSITIVITY TORNADO CHART
# ─────────────────────────────────────────────────────────────────────────────

def plot_sensitivity(sensitivity_data: list[dict]) -> go.Figure:
    """Tornado chart showing ±20% sensitivity of top factors."""
    df = pd.DataFrame(sensitivity_data)
    df = df.sort_values("impact", ascending=True)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="+20% Change", x=df["score_up_20pct"] - df["baseline"],
        y=df["component"], orientation="h",
        marker_color=THEME["success"], base=df["baseline"],
    ))
    fig.add_trace(go.Bar(
        name="-20% Change", x=df["score_down_20pct"] - df["baseline"],
        y=df["component"], orientation="h",
        marker_color=THEME["danger"], base=df["baseline"],
    ))

    fig.add_vline(x=df["baseline"].iloc[0],
                  line=dict(color=THEME["warning"], width=2, dash="dash"),
                  annotation_text="Baseline",
                  annotation_font_color=THEME["warning"])

    fig.update_layout(
        barmode="overlay", xaxis_title="Investment Score",
        height=300, hovermode="y unified",
    )
    return _apply_theme(fig, "🌪️ Sensitivity Analysis (±20% per Component)")


# ─────────────────────────────────────────────────────────────────────────────
# 7. MODEL METRICS DISPLAY
# ─────────────────────────────────────────────────────────────────────────────

def plot_model_metrics(metrics: dict) -> go.Figure:
    """Animated bar card showing R², MAE, MAPE."""
    labels = ["R² Score", "MAE (₹ Lakhs)", "MAPE (%)"]
    values = [
        metrics.get("r2_score", 0),
        metrics.get("mae_inr", 0) / 1e5,    # convert to Lakhs
        metrics.get("mape_pct", 0),
    ]
    colors = [THEME["success"], THEME["warning"], THEME["accent"]]

    fig = go.Figure()
    for label, value, color in zip(labels, values, colors):
        fig.add_trace(go.Bar(
            name=label, x=[label], y=[value],
            marker_color=color,
            text=[f"{value:.2f}"], textposition="outside",
            textfont=dict(size=14, color=color),
        ))

    fig.update_layout(
        showlegend=False, barmode="group",
        yaxis_title="Value", height=280,
    )
    return _apply_theme(fig, "📊 Random Forest Model Performance Metrics")
