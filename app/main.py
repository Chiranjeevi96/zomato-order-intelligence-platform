"""FastAPI service for the Part B models and the Part D assistant (Part E tasks 1 and 4).

Start it from the project root:
    uvicorn app.main:app --host 0.0.0.0 --port 8000
The Part B pipelines are loaded once at startup. The Part D models (embeddings, re-ranker and the
local language model) are loaded once, on the first /support/ask request, and then reused.
"""

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError

from app.schemas import CancelRiskResponse, EtaResponse, OrderRequest, SupportRequest, SupportResponse
from app.serving import load_models, model_info, predict_cancel, predict_eta
from app.support import ask
from mlops.monitoring import Monitor, PredictionLogger

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["models"] = load_models()
    state["monitor"] = Monitor()
    state["logger"] = PredictionLogger()
    yield
    state.clear()


app = FastAPI(title="Zomato Order Intelligence API", version="1.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def count_validation_errors(request: Request, error: RequestValidationError):
    """Invalid bodies still get FastAPI's 422 answer; they are also counted as errors."""
    if "monitor" in state:
        state["monitor"].record_error()
    return await request_validation_exception_handler(request, error)


@app.get("/")
def welcome() -> dict:
    return {"message": "Welcome to the Zomato Order Intelligence API. See /docs for the endpoints."}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/info")
def info() -> dict:
    return model_info(state["models"])


@app.get("/metrics")
def metrics() -> dict:
    return state["monitor"].snapshot()


@app.post("/predict/eta", response_model=EtaResponse)
def eta(order: OrderRequest) -> EtaResponse:
    models, monitor = state["models"], state["monitor"]
    start = time.perf_counter()
    try:
        minutes = predict_eta(models, order.model_dump())
    except Exception:
        monitor.record_error()
        raise
    latency_ms = (time.perf_counter() - start) * 1000
    monitor.record_prediction(latency_ms)
    state["logger"].write("/predict/eta", models["eta_version"], round(minutes, 4),
                          models["eta_test_rmse"], "test_rmse_minutes", latency_ms)
    return EtaResponse(eta_minutes=minutes, model_version=models["eta_version"])


@app.post("/predict/cancel-risk", response_model=CancelRiskResponse)
def cancel_risk(order: OrderRequest) -> CancelRiskResponse:
    models, monitor = state["models"], state["monitor"]
    start = time.perf_counter()
    try:
        probability = predict_cancel(models, order.model_dump())
    except Exception:
        monitor.record_error()
        raise
    flag = int(probability >= models["threshold"])
    latency_ms = (time.perf_counter() - start) * 1000
    monitor.record_prediction(latency_ms, flagged=bool(flag))
    state["logger"].write("/predict/cancel-risk", models["cancel_version"], flag,
                          round(max(probability, 1 - probability), 4), "probability_of_predicted_class", latency_ms)
    return CancelRiskResponse(cancel_probability=probability, flag=flag, threshold=models["threshold"],
                              model_version=models["cancel_version"])


@app.post("/support/ask", response_model=SupportResponse)
def support_ask(body: SupportRequest) -> SupportResponse:
    monitor = state["monitor"]
    start = time.perf_counter()
    try:
        result = ask(body.question)
    except Exception:
        monitor.record_error()
        raise
    latency_ms = (time.perf_counter() - start) * 1000
    monitor.record_prediction(latency_ms)
    similarity = result.get("similarity")
    state["logger"].write("/support/ask", "support-assistant-partD", "refused" if result["refused"] else "answered",
                          None if similarity is None else round(similarity, 4), "retrieval_similarity", latency_ms)
    return SupportResponse(answer=result["answer"], refused=result["refused"], sources=result["sources"],
                           guardrails={**result["guardrails"], "stopped_by": result["stopped_by"]})
