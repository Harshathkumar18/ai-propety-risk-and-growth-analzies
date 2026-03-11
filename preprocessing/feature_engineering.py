"""
=============================================================================
FEATURE ENGINEERING & PREPROCESSING
=============================================================================
Responsibility : Transform raw property inputs into ML-ready feature matrices.

Key Operations:
  1. Categorical encoding  — OrdinalEncoder for high-cardinality features
  2. Derived features      — price-signal proxies derived from raw inputs
  3. Consistent column set — ensures train & inference share identical schema
=============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE SCHEMA
# ─────────────────────────────────────────────────────────────────────────────

CATEGORICAL_FEATURES = ["city", "area", "property_type"]
NUMERICAL_FEATURES   = [
    "size_sqft", "bedrooms", "age_years", "floor_number", "total_floors",
    "parking", "furnished", "distance_to_metro_km",
    "distance_to_hospital_km", "distance_to_school_km",
    # Derived
    "size_per_bedroom", "floor_ratio", "effective_age",
]
TARGET_COLUMN = "price_inr"


# ─────────────────────────────────────────────────────────────────────────────
# DERIVED FEATURE FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds engineered features to the DataFrame in-place style.

    Derived Features:
    ─────────────────
    size_per_bedroom  : average area per bedroom — measures spaciousness
    floor_ratio       : floor_number / total_floors — relative floor height signal
    effective_age     : compresses age impact — older props depreciate faster early
    """
    df = df.copy()

    # Avoid division by zero for Studio/Plot (0 bedrooms)
    df["size_per_bedroom"] = np.where(
        df["bedrooms"] > 0,
        df["size_sqft"] / df["bedrooms"],
        df["size_sqft"],
    )

    # Floor ratio ∈ [0,1]; 0 = ground floor, 1 = top floor
    df["floor_ratio"] = np.where(
        df["total_floors"] > 0,
        df["floor_number"] / df["total_floors"],
        0.0,
    )

    # Effective age: diminishing depreciation curve (sqrt compresses later years)
    df["effective_age"] = np.sqrt(df["age_years"].clip(lower=0))

    return df


# ─────────────────────────────────────────────────────────────────────────────
# SKLEARN PREPROCESSING PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def build_preprocessor(categorical_features=None, numerical_features=None) -> ColumnTransformer:
    """
    Build a ColumnTransformer that:
      - OrdinalEncodes categorical columns (supports unknown→-1 at inference)
      - StandardScales numerical columns
    Returns a *fitted* preprocessor (caller must call .fit_transform on train data).
    """
    if categorical_features is None:
        categorical_features = CATEGORICAL_FEATURES
    if numerical_features is None:
        numerical_features = NUMERICAL_FEATURES

    cat_pipeline = Pipeline([
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    num_pipeline = Pipeline([
        ("scaler", StandardScaler()),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", cat_pipeline, categorical_features),
            ("num", num_pipeline, numerical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


# ─────────────────────────────────────────────────────────────────────────────
# SINGLE PROPERTY INFERENCE HELPER
# ─────────────────────────────────────────────────────────────────────────────

def prepare_single_property(
    city: str,
    area: str,
    property_type: str,
    size_sqft: float,
    bedrooms: int,
    age_years: int,
    budget: float,
) -> pd.DataFrame:
    """
    Convert user-supplied property attributes into a DataFrame row suitable
    for inference through a trained preprocessor.

    Note: floor_number, total_floors, parking, furnished, distances are set
    to sensible defaults/medians when not available at inference time.
    These are filled with city-typical medians during full analysis.
    """
    row = {
        "city":          city,
        "area":          area,
        "property_type": property_type,
        "size_sqft":     float(size_sqft),
        "bedrooms":      int(bedrooms),
        "age_years":     int(age_years),
        # Default values — will be enriched by infrastructure dataset
        "floor_number":          5,
        "total_floors":          12,
        "parking":               1,
        "furnished":             1,
        "distance_to_metro_km":  2.5,
        "distance_to_hospital_km": 1.5,
        "distance_to_school_km": 1.2,
    }
    df = pd.DataFrame([row])
    df = add_derived_features(df)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# UTILITY: minmax normalization to [0,10]
# ─────────────────────────────────────────────────────────────────────────────

def normalize_to_scale(value: float, min_val: float, max_val: float,
                        invert: bool = False) -> float:
    """
    Linearly map `value` from [min_val, max_val] → [0, 10].
    If invert=True, higher raw values → lower normalized scores (e.g., crime).
    """
    if max_val == min_val:
        return 5.0
    normalized = (value - min_val) / (max_val - min_val) * 10
    normalized = float(np.clip(normalized, 0, 10))
    return round(10 - normalized if invert else normalized, 2)
