"""
=============================================================================
SYNTHETIC DATASET GENERATOR
=============================================================================
Purpose : Generate realistic, statistically grounded synthetic datasets for
          Indian property market analysis when real data is unavailable.
Strategy: Use domain-knowledge distributions (price per sqft by city/area,
          AQI ranges, crime indices, elevation/rainfall, etc.) to ensure
          the generated data mirrors real-world patterns closely enough for
          meaningful ML training.
=============================================================================
"""

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# SEED for reproducibility
# ─────────────────────────────────────────────────────────────────────────────
RNG_SEED = 42
rng = np.random.default_rng(RNG_SEED)

# ─────────────────────────────────────────────────────────────────────────────
# DOMAIN CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

CITIES = ["Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai",
          "Pune", "Kolkata", "Ahmedabad", "Jaipur", "Lucknow"]

# Base price per sqft (INR) — mean, std per city
CITY_PRICE_PARAMS = {
    "Mumbai":    (18000, 4500),
    "Delhi":     (12000, 3000),
    "Bangalore": (9500,  2500),
    "Hyderabad": (7000,  1800),
    "Chennai":   (7500,  2000),
    "Pune":      (8000,  2000),
    "Kolkata":   (6000,  1500),
    "Ahmedabad": (5500,  1200),
    "Jaipur":    (5000,  1000),
    "Lucknow":   (4500,   900),
}

# Areas per city with local multipliers (relative to city base)
CITY_AREAS = {
    "Mumbai":    [("Bandra",1.4),("Andheri",1.1),("Thane",0.8),("Navi Mumbai",0.85),("Borivali",0.9)],
    "Delhi":     [("Dwarka",0.9),("Rohini",0.85),("South Delhi",1.4),("Noida",0.95),("Gurugram",1.2)],
    "Bangalore": [("Whitefield",1.1),("Koramangala",1.35),("Hebbal",0.95),("Electronic City",0.85),("Indiranagar",1.25)],
    "Hyderabad": [("Gachibowli",1.2),("Kondapur",1.1),("Madhapur",1.15),("Kukatpally",0.9),("Secunderabad",0.85)],
    "Chennai":   [("Anna Nagar",1.2),("Velachery",0.95),("OMR",1.0),("Adyar",1.3),("Tambaram",0.8)],
    "Pune":      [("Kothrud",1.15),("Hinjewadi",1.05),("Baner",1.1),("Wakad",1.0),("Hadapsar",0.85)],
    "Kolkata":   [("Salt Lake",1.2),("New Town",1.1),("Behala",0.85),("Dum Dum",0.8),("Park Street",1.3)],
    "Ahmedabad": [("Bodakdev",1.15),("Prahlad Nagar",1.1),("Satellite",1.05),("Chandkheda",0.85),("Vastrapur",1.0)],
    "Jaipur":    [("Vaishali Nagar",1.1),("Mansarovar",1.0),("Malviya Nagar",1.15),("Jagatpura",0.9),("Tonk Road",0.85)],
    "Lucknow":   [("Gomti Nagar",1.2),("Hazratganj",1.1),("Aliganj",0.95),("Indira Nagar",1.0),("Mahanagar",0.9)],
}

# Representative Latitude/Longitude per area (lat, lon)
CITY_COORDS = {
    "Mumbai": {
        "Bandra": (19.0596, 72.8295), "Andheri": (19.1136, 72.8697), "Thane": (19.2183, 72.9781),
        "Navi Mumbai": (19.0330, 73.0297), "Borivali": (19.2307, 72.8567)
    },
    "Delhi": {
        "Dwarka": (28.5823, 77.0500), "Rohini": (28.7041, 77.1025), "South Delhi": (28.4817, 77.2493),
        "Noida": (28.5355, 77.3910), "Gurugram": (28.4595, 77.0266)
    },
    "Bangalore": {
        "Whitefield": (12.9698, 77.7500), "Koramangala": (12.9352, 77.6245), "Hebbal": (13.0354, 77.5988),
        "Electronic City": (12.8391, 77.6770), "Indiranagar": (12.9733, 77.6417)
    },
    "Hyderabad": {
        "Gachibowli": (17.4401, 78.3489), "Kondapur": (17.4622, 78.3568), "Madhapur": (17.4483, 78.3915),
        "Kukatpally": (17.4948, 78.3996), "Secunderabad": (17.4399, 78.4983)
    },
    "Chennai": {
        "Anna Nagar": (13.0850, 80.2101), "Velachery": (12.9790, 80.2180), "OMR": (12.8500, 80.2200),
        "Adyar": (13.0033, 80.2550), "Tambaram": (12.9229, 80.1275)
    },
    "Pune": {
        "Kothrud": (18.5074, 73.8077), "Hinjewadi": (18.5913, 73.7389), "Baner": (18.5597, 73.7799),
        "Wakad": (18.5987, 73.7652), "Hadapsar": (18.5089, 73.9259)
    },
    "Kolkata": {
        "Salt Lake": (22.5867, 88.4171), "New Town": (22.5855, 88.4811), "Behala": (22.4990, 88.3103),
        "Dum Dum": (22.6394, 88.4239), "Park Street": (22.5530, 88.3516)
    },
    "Ahmedabad": {
        "Bodakdev": (23.0401, 72.5084), "Prahlad Nagar": (23.0116, 72.5065), "Satellite": (23.0305, 72.5186),
        "Chandkheda": (23.1098, 72.5850), "Vastrapur": (23.0396, 72.5276)
    },
    "Jaipur": {
        "Vaishali Nagar": (26.9080, 75.7483), "Mansarovar": (26.8500, 75.7600), "Malviya Nagar": (26.8550, 75.8050),
        "Jagatpura": (26.8250, 75.8300), "Tonk Road": (26.8500, 75.7900)
    },
    "Lucknow": {
        "Gomti Nagar": (26.8500, 80.9900), "Hazratganj": (26.8467, 80.9461), "Aliganj": (26.8900, 80.9300),
        "Indira Nagar": (26.8800, 81.0000), "Mahanagar": (26.8700, 80.9500)
    }
}

PROPERTY_TYPES = ["Apartment", "Villa", "Plot"]

# AQI profiles per city (mean, std) — WHO/CPCB inspired
CITY_AQI = {
    "Mumbai":    (145, 30), "Delhi":     (210, 55), "Bangalore": (90, 20),
    "Hyderabad": (105, 25), "Chennai":   (95,  22), "Pune":      (100, 24),
    "Kolkata":   (175, 40), "Ahmedabad": (155, 35), "Jaipur":    (160, 38),
    "Lucknow":   (195, 50),
}

# Crime index per city (higher = more crime, 0–100 scale)
CITY_CRIME = {
    "Mumbai":    (55, 12), "Delhi":     (70, 15), "Bangalore": (45, 10),
    "Hyderabad": (40, 9),  "Chennai":   (38,  8), "Pune":      (42, 10),
    "Kolkata":   (60, 13), "Ahmedabad": (48, 11), "Jaipur":    (52, 12),
    "Lucknow":   (65, 14),
}

# Flood prone cities (rainfall mm/year, elevation m)
CITY_FLOOD = {
    "Mumbai":    (2400, 10), "Delhi":     (800,  215), "Bangalore": (900,  920),
    "Hyderabad": (800,  536),"Chennai":   (1400, 6),   "Pune":      (700,  560),
    "Kolkata":   (1600, 5),  "Ahmedabad": (800,  53),  "Jaipur":    (600,  431),
    "Lucknow":   (900,  128),
}


# ─────────────────────────────────────────────────────────────────────────────
# GENERATOR FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def generate_property_dataset(n: int = 3000) -> pd.DataFrame:
    """
    Generate the main property dataset for market value prediction.

    Features:
        city, area, property_type, size_sqft, bedrooms, age_years,
        floor_number, total_floors, parking, furnished, distance_to_metro_km,
        distance_to_hospital_km, distance_to_school_km

    Target:
        price_inr  (actual sale price)
    """
    rows = []
    for _ in range(n):
        city = str(rng.choice(CITIES))
        areas_for_city = CITY_AREAS[city]
        area_idx = int(rng.integers(0, len(areas_for_city)))
        area_name, area_mult = areas_for_city[area_idx]
        area_mult = float(area_mult)
        prop_type = str(rng.choice(PROPERTY_TYPES, p=[0.6, 0.25, 0.15]))

        # Size distribution differs by property type
        if prop_type == "Apartment":
            size = int(rng.normal(1100, 300))
            bedrooms = int(np.clip(rng.choice([1,2,3,4], p=[0.15,0.45,0.30,0.10]), 1, 5))
        elif prop_type == "Villa":
            size = int(rng.normal(2800, 700))
            bedrooms = int(np.clip(rng.choice([3,4,5], p=[0.3,0.45,0.25]), 3, 7))
        else:  # Plot
            size = int(rng.normal(1800, 600))
            bedrooms = 0

        size = max(400, size)
        age = int(np.clip(rng.exponential(8), 0, 40))
        floor_num = int(rng.integers(0, 20)) if prop_type == "Apartment" else 0
        total_floors = max(floor_num + 1, int(rng.integers(floor_num + 1, floor_num + 15)))
        parking = rng.integers(0, 3)
        furnished = rng.choice([0, 1, 2])          # 0=unfurn, 1=semi, 2=fully

        dist_metro    = round(float(rng.exponential(3.5)), 2)
        dist_hospital = round(float(rng.exponential(2.5)), 2)
        dist_school   = round(float(rng.uniform(0.5, 6.0)), 2)

        base_price_sqft, base_std = CITY_PRICE_PARAMS[city]
        price_sqft = rng.normal(base_price_sqft, base_std) * area_mult

        # Property type premium / discount
        if prop_type == "Villa":      price_sqft *= 1.25
        elif prop_type == "Plot":     price_sqft *= 0.75

        # Age depreciation (max 30% for 40-year-old)
        price_sqft *= (1 - 0.0075 * age)

        # Furnishing premium
        price_sqft += furnished * 500

        # Floor premium (higher floors cost more, top is premium)
        if prop_type == "Apartment" and total_floors > 3:
            floor_factor = floor_num / total_floors
            price_sqft *= (1 + 0.08 * floor_factor)

        # Parking premium
        price_sqft += parking * 200

        # Metro proximity discount
        if dist_metro < 1:    price_sqft *= 1.12
        elif dist_metro > 5:  price_sqft *= 0.93

        # Add noise
        price_sqft = max(2000, rng.normal(price_sqft, price_sqft * 0.04))
        price_inr  = int(price_sqft * size)

        rows.append({
            "city": city, "area": area_name, "property_type": prop_type,
            "size_sqft": size, "bedrooms": bedrooms, "age_years": age,
            "floor_number": floor_num, "total_floors": total_floors,
            "parking": parking, "furnished": furnished,
            "distance_to_metro_km": dist_metro,
            "distance_to_hospital_km": dist_hospital,
            "distance_to_school_km": dist_school,
            "price_inr": price_inr,
        })

    df = pd.DataFrame(rows)
    return df


def generate_crime_dataset() -> pd.DataFrame:
    """
    Generate area-wise crime index dataset.
    Each row: city, area, crime_index (0–100, higher = more crime)
    """
    rows = []
    for city, areas in CITY_AREAS.items():
        city_mean, city_std = CITY_CRIME[city]
        for area_name, _area_mult in areas:
            crime_idx = float(np.clip(rng.normal(float(city_mean), float(city_std)), 5, 95))
            rows.append({"city": city, "area": area_name, "crime_index": round(crime_idx, 2)})
    return pd.DataFrame(rows)


def generate_flood_dataset(n: int = 2000) -> pd.DataFrame:
    """
    Generate flood risk dataset for logistic regression.

    Features : annual_rainfall_mm, elevation_m, flood_history (0/1),
               drainage_quality (0–10), river_proximity_km
    Target   : flood_occurred (binary)

    Flood probability is deterministically influenced by:
      high rainfall + low elevation + poor drainage + past floods + near river
    """
    rows = []
    for _ in range(n):
        city = str(rng.choice(CITIES))
        rain_mean, elev_mean = CITY_FLOOD[city]
        rain_mean, elev_mean = float(rain_mean), float(elev_mean)

        rainfall       = max(200, rng.normal(rain_mean, rain_mean * 0.25))
        elevation      = max(1,   rng.normal(elev_mean, elev_mean * 0.30))
        flood_history  = int(rng.random() < (0.4 if rain_mean > 1500 else 0.15))
        drainage       = round(float(rng.uniform(2, 10)), 1)
        river_proximity= round(float(rng.exponential(8)), 2)

        # Logit-based probability for label generation
        logit = (-3.5
                 + 0.0015 * rainfall
                 - 0.003  * elevation
                 + 1.2    * flood_history
                 - 0.2    * drainage
                 - 0.05   * river_proximity)
        prob = 1 / (1 + np.exp(-logit))
        flood_occurred = int(rng.random() < prob)

        rows.append({
            "city": city,
            "annual_rainfall_mm": round(rainfall, 1),
            "elevation_m":        round(elevation, 1),
            "flood_history":      flood_history,
            "drainage_quality":   drainage,
            "river_proximity_km": round(min(river_proximity, 50), 2),
            "flood_occurred":     flood_occurred,
        })

    return pd.DataFrame(rows)


def generate_aqi_dataset() -> pd.DataFrame:
    """
    Generate AQI dataset with area-level granularity.
    Includes PM2.5, PM10, NO2, SO2 levels alongside composite AQI.
    """
    rows = []
    for city, areas in CITY_AREAS.items():
        aqi_mean, aqi_std = CITY_AQI[city]
        aqi_mean, aqi_std = float(aqi_mean), float(aqi_std)
        for area_name, area_mult in areas:
            area_mult = float(area_mult)
            # Industrial / residential area affects AQI
            local_mult = 1 / area_mult * 0.5 + 0.5  # inverse of price mult
            aqi = float(np.clip(rng.normal(aqi_mean * local_mult, aqi_std), 20, 500))
            pm25 = round(aqi * rng.uniform(0.35, 0.45), 1)
            pm10 = round(aqi * rng.uniform(0.55, 0.70), 1)
            no2  = round(rng.uniform(10, 80), 1)
            so2  = round(rng.uniform(5, 50), 1)
            rows.append({
                "city": city, "area": area_name,
                "aqi": round(aqi, 1), "pm25_ugm3": pm25,
                "pm10_ugm3": pm10, "no2_ppb": no2, "so2_ppb": so2,
            })
    return pd.DataFrame(rows)


def generate_infrastructure_dataset() -> pd.DataFrame:
    """
    Generate infrastructure / accessibility scores for each city-area pair.
    Distances in km. Number of facilities within 3 km radius.
    """
    rows = []
    for city, areas in CITY_AREAS.items():
        for area_name, area_mult in areas:
            # Better priced areas tend to have better infra
            infra_base = float(area_mult)  # use price multiplier as a proxy

            schools_nearby   = int(np.clip(rng.poisson(infra_base * 4), 0, 15))
            hospitals_nearby = int(np.clip(rng.poisson(infra_base * 2), 0, 8))
            metro_dist       = round(max(0.3, rng.exponential(3.0 / infra_base)), 2)
            bus_routes       = int(np.clip(rng.poisson(infra_base * 5), 1, 20))
            markets_nearby   = int(np.clip(rng.poisson(infra_base * 6), 1, 20))
            park_dist        = round(max(0.1, rng.exponential(2.0 / infra_base)), 2)

            rows.append({
                "city": city, "area": area_name,
                "schools_within_3km":   schools_nearby,
                "hospitals_within_3km": hospitals_nearby,
                "metro_distance_km":    metro_dist,
                "bus_routes_count":     bus_routes,
                "markets_within_3km":   markets_nearby,
                "park_distance_km":     park_dist,
            })
    return pd.DataFrame(rows)


def generate_price_history_dataset() -> pd.DataFrame:
    """
    Generate 10-year historical price index dataset per city-area pair.
    Includes annual price per sqft from 2014 to 2024.
    Used for 5-year growth forecasting.
    """
    years = list(range(2014, 2025))
    rows  = []
    for city, areas in CITY_AREAS.items():
        base, _ = CITY_PRICE_PARAMS[city]
        base = float(base)
        for area_name, mult in areas:
            mult = float(mult)
            area_base = base * mult
            # Each city has a CAGR between 4% and 10%
            cagr = rng.uniform(0.04, 0.10)
            prices = {}
            for i, yr in enumerate(years):
                trend   = area_base * ((1 + cagr) ** i)
                noise   = rng.normal(0, trend * 0.03)
                # Dip in 2020 (COVID impact)
                covid_factor = 0.92 if yr == 2020 else (0.96 if yr == 2021 else 1.0)
                prices[f"price_{yr}"] = round((trend + noise) * covid_factor, 0)
            rows.append({"city": city, "area": area_name, "avg_cagr": round(cagr, 4), **prices})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# CONVENIENCE: generate & cache all datasets
# ─────────────────────────────────────────────────────────────────────────────

def get_all_datasets() -> dict:
    """Return a dict with all synthetic datasets, generated once per run."""
    return {
        "property":        generate_property_dataset(3000),
        "crime":           generate_crime_dataset(),
        "flood":           generate_flood_dataset(2000),
        "aqi":             generate_aqi_dataset(),
        "infrastructure":  generate_infrastructure_dataset(),
        "price_history":   generate_price_history_dataset(),
    }


if __name__ == "__main__":
    datasets = get_all_datasets()
    for name, df in datasets.items():
        print(f"[{name:20s}] shape={df.shape}  columns={list(df.columns)[:6]}")
