"""Проверки HTTP-интерфейса.

Сервер не запускается: TestClient вызывает приложение напрямую. Модель
подставляется маленькая, поэтому тесты идут и на машине без обученной модели;
только последний тест работает с настоящей и пропускается, если её нет.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import src.api as api
from src.predict import MODEL_FILE, predict_frame
from src.schema import FEATURES


@pytest.fixture
def client(monkeypatch, tiny_model, features_list):
    monkeypatch.setattr(api, "get_model", lambda: (tiny_model, features_list))
    return TestClient(api.app)


@pytest.fixture
def record(raw_frame) -> dict[str, float]:
    return {name: float(raw_frame.iloc[0][name]) for name in FEATURES}


def test_health(client) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_returns_one_number_per_record(client, record) -> None:
    response = client.post("/predict", json={"records": [record, record]})
    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert len(predictions) == 2
    assert all(p >= 0 for p in predictions)


def test_api_uses_the_same_code_path_as_batch_predict(
    client, record, tiny_model, features_list
) -> None:
    import pandas as pd

    expected = predict_frame(tiny_model, features_list, pd.DataFrame([record]))
    response = client.post("/predict", json={"records": [record]})
    assert response.json()["predictions"] == [round(float(expected[0]), 1)]


def test_invalid_value_is_rejected_before_model(client, record) -> None:
    bad = dict(record, LDA_00=1.5)
    response = client.post("/predict", json={"records": [bad]})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][-1] == "LDA_00"


def test_binary_flag_must_be_zero_or_one(client, record) -> None:
    response = client.post("/predict", json={"records": [dict(record, is_weekend=2)]})
    assert response.status_code == 422


def test_missing_field_is_rejected(client, record) -> None:
    incomplete = {k: v for k, v in record.items() if k != "num_hrefs"}
    response = client.post("/predict", json={"records": [incomplete]})
    assert response.status_code == 422


def test_empty_list_is_rejected(client) -> None:
    response = client.post("/predict", json={"records": []})
    assert response.status_code == 422


def test_untrained_model_gives_503(monkeypatch, record) -> None:
    def _missing():
        raise FileNotFoundError("models/model.joblib")

    monkeypatch.setattr(api, "get_model", _missing)
    response = TestClient(api.app).post("/predict", json={"records": [record]})
    assert response.status_code == 503


@pytest.mark.skipif(
    not MODEL_FILE.exists(), reason="модель не обучена: сначала dvc repro"
)
def test_real_model_end_to_end(record) -> None:
    api.get_model.cache_clear()
    response = TestClient(api.app).post("/predict", json={"records": [record]})
    assert response.status_code == 200
    assert response.json()["predictions"][0] >= 0
