from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "cleaned_airbnb_data.csv"
MODEL_PATH = BASE_DIR / "final_airbnb_price_model.pkl"
DB_PATH = BASE_DIR / "backend" / "predictions.db"

app = FastAPI(
    title="Airbnb Dynamic Pricing Recommendation API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ListingInput(BaseModel):
    neighbourhood_group: str = Field(..., examples=["Manhattan"])
    neighbourhood: str = Field(..., examples=["Midtown"])
    room_type: str = Field(..., examples=["Entire home/apt"])
    minimum_nights: int = Field(..., ge=1, examples=[3])
    number_of_reviews: int = Field(..., ge=0, examples=[25])
    reviews_per_month: float = Field(..., ge=0.0, examples=[1.8])
    calculated_host_listings_count: int = Field(..., ge=1, examples=[2])
    availability_365: int = Field(..., ge=0, le=365, examples=[180])


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS price_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                neighbourhood_group TEXT NOT NULL,
                neighbourhood TEXT NOT NULL,
                room_type TEXT NOT NULL,
                minimum_nights INTEGER NOT NULL,
                number_of_reviews INTEGER NOT NULL,
                reviews_per_month REAL NOT NULL,
                calculated_host_listings_count INTEGER NOT NULL,
                availability_365 INTEGER NOT NULL,
                recommended_price REAL NOT NULL
            )
            """
        )
        conn.commit()


def log_prediction(payload: ListingInput, recommended_price: float) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO price_predictions (
                created_at, neighbourhood_group, neighbourhood, room_type,
                minimum_nights, number_of_reviews, reviews_per_month,
                calculated_host_listings_count, availability_365, recommended_price
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                payload.neighbourhood_group,
                payload.neighbourhood,
                payload.room_type,
                payload.minimum_nights,
                payload.number_of_reviews,
                payload.reviews_per_month,
                payload.calculated_host_listings_count,
                payload.availability_365,
                recommended_price,
            ),
        )
        conn.commit()


def load_model() -> Any:
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


def load_reference_df() -> pd.DataFrame | None:
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return None


def get_lat_lon(listing: ListingInput, ref_df: pd.DataFrame | None) -> tuple[float, float]:
    default_lat, default_lon = 40.7128, -74.0060
    if ref_df is None or not {"latitude", "longitude"}.issubset(ref_df.columns):
        return default_lat, default_lon

    if "neighbourhood" in ref_df.columns:
        sub = ref_df[ref_df["neighbourhood"].astype(str).str.lower() == listing.neighbourhood.lower()]
        if not sub.empty:
            return float(sub["latitude"].median()), float(sub["longitude"].median())

    if "neighbourhood_group" in ref_df.columns:
        sub = ref_df[
            ref_df["neighbourhood_group"].astype(str).str.lower() == listing.neighbourhood_group.lower()
        ]
        if not sub.empty:
            return float(sub["latitude"].median()), float(sub["longitude"].median())

    return float(ref_df["latitude"].median()), float(ref_df["longitude"].median())


def build_model_input(listing: ListingInput, model: Any, ref_df: pd.DataFrame | None) -> pd.DataFrame:
    lat, lon = get_lat_lon(listing, ref_df)

    # Derived category labels matching common NYC Airbnb feature engineering
    if listing.availability_365 <= 120:
        avail_cat = "Low"
    elif listing.availability_365 <= 240:
        avail_cat = "Medium"
    else:
        avail_cat = "High"

    if listing.minimum_nights <= 7:
        stay_cat = "Short stays"
    elif listing.minimum_nights <= 30:
        stay_cat = "Medium stays"
    else:
        stay_cat = "Long stays"

    if listing.reviews_per_month < 0.5:
        review_cat = "Low engagement"
    elif listing.reviews_per_month < 2.0:
        review_cat = "Moderate"
    else:
        review_cat = "High engagement"

    row: dict[str, Any] = {
        "minimum_nights": listing.minimum_nights,
        "number_of_reviews": listing.number_of_reviews,
        "reviews_per_month": listing.reviews_per_month,
        "calculated_host_listings_count": listing.calculated_host_listings_count,
        "availability_365": listing.availability_365,
        "latitude": lat,
        "longitude": lon,
        f"neighbourhood_group_{listing.neighbourhood_group}": 1,
        f"neighbourhood_{listing.neighbourhood}": 1,
        f"room_type_{listing.room_type}": 1,
        f"availability_category_{avail_cat}": 1,
        f"minimum_nights_category_{stay_cat}": 1,
        f"reviews_per_month_category_{review_cat}": 1,
    }

    df = pd.DataFrame([row])
    expected_cols = getattr(model, "feature_names_in_", None)
    if expected_cols is not None:
        df = df.reindex(columns=list(expected_cols), fill_value=0)
    return df


MODEL = load_model()
REF_DF = load_reference_df()
init_db()


@app.get("/")
def home() -> dict[str, str]:
    return {
        "message": "Airbnb Dynamic Pricing Recommendation API is running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health_check() -> dict[str, Any]:
    expected_cols = list(getattr(MODEL, "feature_names_in_", [])) if MODEL is not None else []
    return {
        "status": "ok",
        "model_loaded": MODEL is not None,
        "model_path": str(MODEL_PATH),
        "expected_feature_count": len(expected_cols),
    }


@app.post("/predict")
def predict_price(listing: ListingInput) -> dict[str, Any]:
    if MODEL is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model not found at '{MODEL_PATH}'.",
        )

    X_input = build_model_input(listing, MODEL, REF_DF)
    raw_pred = float(MODEL.predict(X_input)[0])

    # If your model was trained on log1p(price), expm1 converts back to USD.
    # If raw_pred already looks like a dollar amount (e.g. > 20), check your notebook's target scale.
    recommended_price = round(max(10.0, float(np.expm1(raw_pred))), 2)
    suggested_range = {
        "min_nightly_usd": round(recommended_price * 0.9, 2),
        "max_nightly_usd": round(recommended_price * 1.1, 2),
    }

    log_prediction(listing, recommended_price)

    return {
        "recommended_nightly_price_usd": recommended_price,
        "suggested_range_usd": suggested_range,
        "matched_features_count": int(X_input.shape[1]),
    }


@app.get("/market-stats")
def market_stats() -> dict[str, Any]:
    if REF_DF is None:
        raise HTTPException(status_code=404, detail=f"Dataset not found at '{DATA_PATH}'.")

    by_room = (
        REF_DF.groupby("room_type", dropna=False)["price"]
        .mean()
        .round(2)
        .to_dict()
        if {"room_type", "price"}.issubset(REF_DF.columns)
        else {}
    )
    by_borough = (
        REF_DF.groupby("neighbourhood_group", dropna=False)["price"]
        .mean()
        .round(2)
        .to_dict()
        if {"neighbourhood_group", "price"}.issubset(REF_DF.columns)
        else {}
    )

    return {
        "total_listings": int(len(REF_DF)),
        "avg_price_usd": round(float(REF_DF["price"].mean()), 2) if "price" in REF_DF.columns else None,
        "avg_price_by_room_type": by_room,
        "avg_price_by_borough": by_borough,
    }