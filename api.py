"""FastAPI-сервис: загружает готовый Pipeline из volume и отдаёт предсказания."""
from __future__ import annotations

import json
import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.features import normalize_frame

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Только загрузка готовой модели - никакого обучения при старте
    with open(MODEL_DIR / "model.pkl", "rb") as f:
        state["pipeline"] = pickle.load(f)
    with open(MODEL_DIR / "model_meta.json", encoding="utf-8") as f:
        state["meta"] = json.load(f)
    yield
    state.clear()


app = FastAPI(title="ML Pipeline API", version="1.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    features: dict[str, Any] = Field(
        ..., description="Признаки объекта {имя: значение}. Пропущенные признаки заполняются автоматически.")


class PredictResponse(BaseModel):
    prediction: float | int | str
    task: str
    ignored_features: list[str] = []


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "pipeline" in state}


@app.get("/schema")
def schema():
    m = state["meta"]
    return {k: m[k] for k in ("task", "target", "numeric_features", "categorical_features", "metrics")}


@app.get("/example")
def example():
    """Готовое тело запроса для POST /predict (реальная строка из тестовой выборки)."""
    return {"features": state["meta"]["example"]}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    meta = state["meta"]
    known = set(meta["numeric_features"]) | set(meta["categorical_features"])
    ignored = sorted(set(req.features) - known)
    if not set(req.features) & known:
        raise HTTPException(status_code=422, detail=f"Нет ни одного известного признака. Ожидаются: {sorted(known)}")
    X = normalize_frame(pd.DataFrame([req.features]), meta["numeric_features"], meta["categorical_features"])
    try:
        pred = state["pipeline"].predict(X)[0]
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=422, detail=f"Не удалось получить предсказание: {exc}") from exc
    pred = pred.item() if hasattr(pred, "item") else pred
    return PredictResponse(prediction=pred, task=meta["task"], ignored_features=ignored)
