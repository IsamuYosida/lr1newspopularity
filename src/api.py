"""HTTP-интерфейс к модели: минимальный сервис на FastAPI.

Запуск локально или в Colab:  uvicorn src.api:app --port 8000
В лабораторной работе сервис не разворачивается в интернете: его поведение
проверяется тестами через TestClient, которому отдельный сервер не нужен.

Модель запроса строится из тех же диапазонов, что и схема данных
(src/schema.py): допустимое на входе обучения и допустимое на входе сервиса
описано в одном месте.
"""

from __future__ import annotations

from functools import lru_cache

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, create_model

from src.predict import MODEL_FILE, predict_frame
from src.schema import BINARY_FEATURES, NUMERIC_RANGES

app = FastAPI(title="Online News Popularity — прогноз числа репостов", version="1.0")


def _observation_model() -> type[BaseModel]:
    """Одна статья в том виде, в каком приходят исходные признаки."""
    fields: dict = {}
    for name, (low, high) in NUMERIC_RANGES.items():
        bounds = {}
        if low is not None:
            bounds["ge"] = low
        if high is not None:
            bounds["le"] = high
        fields[name] = (float, Field(**bounds))
    for name in BINARY_FEATURES:
        fields[name] = (int, Field(ge=0, le=1))
    return create_model("Observation", **fields)


Observation = _observation_model()


class PredictRequest(BaseModel):
    records: list[Observation] = Field(min_length=1, max_length=1000)


class PredictResponse(BaseModel):
    predictions: list[float]
    model_version: str


@lru_cache(maxsize=1)
def get_model() -> tuple:
    """Модель и порядок её признаков; загружается один раз за процесс."""
    model = joblib.load(MODEL_FILE)
    return model, list(model.feature_names_in_)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    try:
        model, features = get_model()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503, detail="Модель не обучена: выполните dvc repro"
        ) from exc

    frame = pd.DataFrame([r.model_dump() for r in request.records])
    predictions = predict_frame(model, features, frame)
    return PredictResponse(
        predictions=[round(float(p), 1) for p in predictions],
        model_version=str(MODEL_FILE),
    )
