
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import uvicorn
import os
import sys

# Ensure parent directory is in path for module imports
PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PARENT_DIR not in sys.path:
    sys.path.append(PARENT_DIR)

from core_logic import initialize_models, run_analysis
from data.generator import CITIES, CITY_AREAS, CITY_COORDS

app = FastAPI(title="AI Property Analyzer API")

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify the actual frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Models ---
class PropertyInput(BaseModel):
    city: str
    area: str
    property_type: str
    size_sqft: int
    bedrooms: int
    age_years: int
    budget_lakhs: float

class ComparisonInput(BaseModel):
    properties: List[PropertyInput]

# --- Endpoints ---

@app.on_event("startup")
async def startup_event():
    print("Initialize AI Models...")
    initialize_models()
    print("Models Ready.")

@app.get("/config")
async def get_config():
    """Returns available cities and areas."""
    return {
        "cities": CITIES,
        "city_areas": {city: [a[0] for a in areas] for city, areas in CITY_AREAS.items()},
        "city_coords": CITY_COORDS
    }

@app.post("/analyze")
async def analyze_property(item: PropertyInput):
    try:
        results = run_analysis(
            item.city, item.area, item.property_type,
            item.size_sqft, item.bedrooms, item.age_years,
            item.budget_lakhs * 100000
        )
        # Attach coordinates
        coords = CITY_COORDS.get(item.city, {}).get(item.area, (0, 0))
        results["coords"] = {"lat": coords[0], "lng": coords[1]}
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/compare")
async def compare_properties(data: ComparisonInput):
    results = []
    for item in data.properties:
        try:
            res = run_analysis(
                item.city, item.area, item.property_type,
                item.size_sqft, item.bedrooms, item.age_years,
                item.budget_lakhs * 100000
            )
            # Attach coordinates
            coords = CITY_COORDS.get(item.city, {}).get(item.area, (0, 0))
            res["coords"] = {"lat": coords[0], "lng": coords[1]}
            results.append(res)
        except Exception as e:
            print(f"Error analyzing {item.city}: {e}")
            continue
    return results

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
