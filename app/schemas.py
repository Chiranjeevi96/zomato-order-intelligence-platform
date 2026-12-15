"""Request and response bodies for the API, validated by Pydantic (Part E task 1)."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

City = Literal["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
Weather = Literal["clear", "rain", "heavy_rain"]
PaymentMode = Literal["upi", "card", "cod", "wallet"]


class OrderRequest(BaseModel):
    """One order as the app knows it when the estimate is shown. Unknown fields are rejected."""

    model_config = ConfigDict(extra="forbid")

    restaurant_id: int = Field(ge=1)
    order_ts: datetime
    city: City
    items: int = Field(ge=1, le=50)
    order_value_inr: float = Field(gt=0)
    distance_km: float | None = Field(default=None, ge=0)
    rider_load: float | None = Field(default=None, ge=0)
    weather: Weather | None = None
    payment_mode: PaymentMode
    promo_used: int = Field(ge=0, le=1)


class EtaResponse(BaseModel):
    eta_minutes: float
    model_version: str


class CancelRiskResponse(BaseModel):
    cancel_probability: float
    flag: int
    threshold: float
    model_version: str


class SupportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=1000)


class SupportResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[str]
    guardrails: dict
