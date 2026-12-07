"""Part B - feature engineering for the ETA and cancellation models.

build_features(df, freq_counts) is the FIRST step of every saved pipeline,
wrapped as FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}),
so training and serving always build features with exactly the same code.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESTAURANTS_PATH = PROJECT_ROOT / "data" / "restaurants.csv"

PEAK_HOURS = (19, 21)                      # peak flag: 19:00 to 21:59, inclusive
DISTANCE_BAND_EDGES = [0, 2, 5, np.inf]    # binned feature: short / medium / long
DISTANCE_BAND_LABELS = ["short", "medium", "long"]

# Columns the model uses (everything else is dropped by the column transformer).
NUMERIC_FEATURES = [
    "distance_km", "rider_load", "items", "order_value_inr", "promo_used",
    "avg_prep_min", "rating", "price_tier",
    "hour_sin", "hour_cos", "is_peak", "restaurant_freq", "distance_x_rain",
]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_band"]

# Leakage register: every orders.csv column that is NOT used as a feature, and why.
LEAKAGE_REGISTER = {
    "delivery_time_min": "The target itself: using it as an input would be perfect leakage.",
    "order_id": "Identifier with no meaning; the model would memorise rows instead of learning patterns.",
    "cancelled": "An outcome recorded after the order; not known when the estimate is shown.",
    "refund_issued": "An outcome recorded after the order (only after a cancellation or problem).",
    "prep_time_min": ("Excluded (decision B): the actual kitchen time is only known after cooking, "
                      "after the estimate is shown; the restaurant's avg_prep_min is used instead."),
    "rider_load": ("KEPT (decision B): the estimate is shown and refreshed once a rider is assigned, "
                   "and the rider's current load is known at that moment."),
    "customer_id": "Identifier; 1,800 ids would let the model memorise customers instead of generalising.",
    "restaurant_id": "Raw id not used; replaced by restaurant_freq (training-set order count per restaurant).",
    "order_ts": "Raw timestamp not used; replaced by hour_sin, hour_cos and is_peak.",
}


@lru_cache(maxsize=1)
def _load_restaurants() -> pd.DataFrame:
    """Read restaurants.csv once per process and reuse it."""
    return pd.read_csv(RESTAURANTS_PATH)


def build_features(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """Add model features to a copy of an orders DataFrame.

    (a) join restaurants.csv, (b) hour and peak flag, (c) hour as sine/cosine,
    (d) restaurant frequency from training counts (unseen id -> 0),
    (e) one interaction (distance x rain) and one binned feature (distance band).
    """
    out = df.copy()

    # (a) restaurant attributes; a left join keeps every order
    restaurants = _load_restaurants()
    out = out.drop(columns=[c for c in restaurants.columns if c != "restaurant_id" and c in out.columns])
    out = out.merge(restaurants, on="restaurant_id", how="left")

    # (b) hour and peak flag; ISO format is explicit, so nothing is guessed
    hour = pd.to_datetime(out["order_ts"], format="ISO8601").dt.hour
    out["hour"] = hour
    out["is_peak"] = hour.between(*PEAK_HOURS).astype(int)

    # (c) cyclical hour: 23:00 and 00:00 end up next to each other on the circle
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    # (d) frequency encoding learned from the training set; unseen restaurants get 0
    out["restaurant_freq"] = out["restaurant_id"].map(freq_counts).fillna(0).astype(float)

    # (e) interaction and binned features (missing distance stays missing; imputed later)
    is_rain = out["weather"].isin(["rain", "heavy_rain"]).astype(int)
    out["distance_x_rain"] = out["distance_km"] * is_rain
    out["distance_band"] = pd.cut(out["distance_km"], bins=DISTANCE_BAND_EDGES,
                                  labels=DISTANCE_BAND_LABELS, right=False).astype("object")
    return out


def make_preprocessor(freq_counts: dict, linear: bool, extra_numeric: tuple =()) -> Pipeline:
    """build_features, then impute / scale / one-hot. Fitted on training data only.

    linear=True drops the first dummy of each category (avoids the dummy trap
    for models with an intercept); tree models keep every dummy.
    extra_numeric adds columns to the numeric list; it is used only for the 
    Stage 2 leakage demonstration, never for a model that is kept.
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first" if linear else None,
                                 handle_unknown="ignore", sparse_output=False)),
    ])
    columns = ColumnTransformer(
        [("num", numeric, NUMERIC_FEATURES + list(extra_numeric)), 
         ("cat", categorical, CATEGORICAL_FEATURES)],
        remainder="drop",
    )
    return Pipeline([
        ("build_features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("columns", columns),
    ])