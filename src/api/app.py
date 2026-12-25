"""
FastAPI service: serve the champion model and expose monitoring state.

Endpoints
    GET  /health              liveness + which model version is serving
    POST /predict             score records with the current champion
    GET  /monitoring/timeline drift + performance history
    GET  /monitoring/features feature drift frequency ranking
    GET  /models              the model registry
"""

from __future__ import annotations

import os
import time

from typing import Optional

import json
import logging
import secrets
import threading
import uuid
from collections import deque

from fastapi import Request, Header, Depends
from fastapi.responses import JSONResponse, PlainTextResponse
from opentelemetry.sdk.trace import TracerProvider
from src.api.console import router
from src.api.monitoring import Monitor, lifespan
from dashboard.demo import preview
from src.artifacts import verified
from src.db.models import Observation
from src.operations import record_label, status, rollback
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.data.loader import FEATURES
from src.db.repository import DriftRepository

app = FastAPI(
    lifespan=lifespan,
    title="DriftGuard",
    description="Drift-monitored model serving with a champion-challenger registry",
    version="1.0.0",
)

app.state.monitor = Monitor(30)
_repo: Optional[DriftRepository] = None
_lock = threading.Lock()
_cache = {}
_recent = deque()
_counts = {}
_tracer = TracerProvider().get_tracer("driftguard")


def repo():
    global _repo
    if _repo is None:
        with _lock:
            if _repo is None:
                _repo = DriftRepository(os.getenv("DATABASE_URL"))
    return _repo


def authorized(x_api_key: str = Header("")):
    expected = os.getenv("DG_API_KEY")
    if not expected or not secrets.compare_digest(expected.encode(), x_api_key.encode()):
        raise HTTPException(401, "API key required")
    now = time.monotonic()
    with _lock:
        while _recent and now - _recent[0] >= 60:
            _recent.popleft()
        if len(_recent) >= int(os.getenv("DG_RATE", "120")):
            raise HTTPException(429, "Request quota exceeded")
        _recent.append(now)


@app.middleware("http")
async def observe(request: Request, call_next):
    started = time.monotonic()
    uid = uuid.uuid4().hex
    with _tracer.start_as_current_span("http.request") as span:
        trace = format(span.get_span_context().trace_id, "032x")
        try:
            response = await call_next(request)
        except Exception:
            logging.exception("Request failed %s", uid)
            response = JSONResponse({"detail": "Service unavailable"}, 503)
        route = getattr(request.scope.get("route"), "path", "other")
        span.update_name(route)
        span.set_attribute("http.response.status_code", response.status_code)
        response.headers["X-Request-ID"] = uid
        response.headers["X-Trace-ID"] = trace
        key = (route, response.status_code)
        with _lock:
            _counts[key] = _counts.get(key, 0) + 1
        logging.getLogger("uvicorn.error").info(json.dumps(dict(
            request_id=uid, trace_id=trace, route=route, status=response.status_code,
            ms=round((time.monotonic()-started)*1000,2))))
        return response


@app.get("/metrics", dependencies=[Depends(authorized)])
def metrics():
    with _lock:
        return PlainTextResponse("".join(
            f'driftguard_requests_total{{route="{path}",status="{code}"}} {count}\\n'
            for (path, code), count in _counts.items()))


@app.get("/livez")
def live():
    return {"status":"alive"}


def load_champion():
    champ = repo().get_champion()
    if champ is None:
        raise HTTPException(503, "No champion")
    digest = verified(champ)["sha256"]
    with _lock:
        if digest not in _cache:
            estimator = verified(champ, load=True)
            _cache.clear()
            _cache[digest] = estimator
        return _cache[digest], champ.version


@app.get("/readyz")
def ready():
    _, version = load_champion()
    return {"status":"ready", "version": version}


@app.get("/monitoring/snapshot", dependencies=[Depends(authorized)])
def snapshot():
    return app.state.monitor.read(repo())


@app.get("/operations", dependencies=[Depends(authorized)])
def operations():
    return status(repo())


class Outcome(BaseModel):
    label: int = Field(ge=0, le=1, strict=True)


@app.post("/labels/{uid}", dependencies=[Depends(authorized)])
def label(uid: uuid.UUID, outcome: Outcome):
    try:
        record_label(repo(), str(uid), outcome.label)
    except LookupError:
        raise HTTPException(404, "Unknown prediction")
    except ValueError:
        raise HTTPException(409, "Label already recorded")
    app.state.monitor.invalidate()
    return {"status":"recorded"}


class Rollback(BaseModel):
    model_config = {"str_strip_whitespace": True}
    version: int = Field(ge=1, strict=True)
    reason: str = Field(min_length=3, max_length=200)


@app.post("/rollback", dependencies=[Depends(authorized)])
def revert(body: Rollback, x_admin_key: str = Header("")):
    expected = os.getenv("DG_ADMIN_KEY")
    if not expected or not secrets.compare_digest(expected.encode(), x_admin_key.encode()):
        raise HTTPException(403, "Operator key required")
    try:
        rollback(repo(), body.version, body.reason)
    except ValueError:
        raise HTTPException(409, "Invalid rollback target")
    app.state.monitor.invalidate()
    return ready()


class Record(BaseModel):
    nswprice: float = Field(..., ge=0, le=1)
    nswdemand: float = Field(..., ge=0, le=1)
    vicprice: float = Field(..., ge=0, le=1)
    vicdemand: float = Field(..., ge=0, le=1)
    transfer: float = Field(..., ge=0, le=1)
    period: float = Field(..., ge=0, le=1)
    day: int = Field(..., ge=1, le=7)


class PredictRequest(BaseModel):
    records: list[Record] = Field(min_length=1, max_length=512)


@app.get("/health")
def health():
    champ = repo().get_champion()
    return {
        "status": "ok",
        "champion_version": champ.version if champ else None,
        "champion_val_accuracy": champ.val_accuracy if champ else None,
    }


@app.post("/predict", dependencies=[Depends(authorized)])
def predict(req: PredictRequest, preview: bool = False):
    """Use preview for what-if scenarios that should not wait for outcomes."""
    model, version = load_champion()
    if model is None:
        raise HTTPException(503, "no champion model registered; run the pipeline first")

    df = pd.DataFrame([r.model_dump() for r in req.records])[FEATURES]
    t0 = time.perf_counter()
    preds = model.predict(df)
    probs = model.predict_proba(df)[:, 1]
    latency_ms = (time.perf_counter() - t0) * 1000

    ids = [None] * len(preds)
    if not preview:
        ids = [str(uuid.uuid4()) for _ in preds]
        with repo().session() as s:
            s.add_all(Observation(id=uid, version=version, prediction=int(p))
                      for uid,p in zip(ids,preds))
        app.state.monitor.invalidate()
    return {
        "model_version": version,
        "n_records": len(df),
        "latency_ms": round(latency_ms, 2),
        "predictions": [
            {"prediction_id": uid, "prediction": int(p), "probability_up": round(float(q), 4)}
            for uid, p, q in zip(ids, preds, probs)
        ],
    }


@app.get("/monitoring/timeline", dependencies=[Depends(authorized)])
def timeline():
    return {"timeline": repo().timeline()}


@app.get("/monitoring/features", dependencies=[Depends(authorized)])
def features(limit: int = 10):
    return {"features": repo().most_drifted_features(limit)}


@app.get("/models", dependencies=[Depends(authorized)])
def models():
    return {"models": repo().model_history()}


@router.post("/preview")
def benchmark_preview(record: Record):
    return preview(record.model_dump())


app.include_router(router, prefix="/console", dependencies=[Depends(authorized)])
