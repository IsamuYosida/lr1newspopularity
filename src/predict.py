"""Пакетное предсказание для новой порции данных.

    python -m src.predict --input data/stream/new.csv --output reports/predictions.csv
    python -m src.predict --input ... --from-registry champion

Источник модели: локальный файл models/model.joblib (по умолчанию) или версия
из реестра MLflow по алиасу.

Модель обучена на log1p(shares), поэтому её ответ возвращается в исходную
шкалу через expm1 — ровно так же, как это делает этап evaluate.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pandera.errors import SchemaErrors

from src.featurize import build_features
from src.schema import validate_features, violations_table
from src.utils import ensure_parent, get_logger, load_params

log = get_logger("predict")

MODEL_FILE = Path("models/model.joblib")


def load_local(path: Path = MODEL_FILE) -> tuple:
    """Модель из файла и список признаков, на которых она обучалась."""
    model = joblib.load(path)
    return model, list(model.feature_names_in_)


def load_from_registry(model_name: str, alias: str) -> tuple:
    """Модель из реестра MLflow по алиасу (champion / challenger)."""
    import mlflow

    model = mlflow.sklearn.load_model(f"models:/{model_name}@{alias}")
    return model, list(model.feature_names_in_)


def prepare_features(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Признаки тем же кодом, что в пайплайне, в порядке, который ждёт модель.

    Лишние колонки (url, shares) отбрасываются; недостающий признак становится
    пустой колонкой, а не сдвигает остальные.
    """
    return build_features(frame).reindex(columns=features)


def to_shares(log_prediction) -> np.ndarray:
    """Из шкалы log1p в число репостов; отрицательных значений не бывает."""
    return np.maximum(0.0, np.expm1(np.asarray(log_prediction, dtype=float)))


def predict_frame(model, features: list[str], frame: pd.DataFrame) -> np.ndarray:
    """Предсказание в исходной шкале для таблицы с признаками."""
    return to_shares(model.predict(prepare_features(frame, features)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/predictions.csv"))
    parser.add_argument("--from-registry", default=None, help="алиас модели в реестре")
    args = parser.parse_args()

    if args.from_registry:
        params = load_params()
        model, features = load_from_registry(
            params["mlflow"]["model_name"], args.from_registry
        )
        source = f"реестр, алиас {args.from_registry}"
    else:
        model, features = load_local()
        source = str(MODEL_FILE)

    frame = pd.read_csv(args.input)
    frame.columns = frame.columns.str.strip()
    try:
        validate_features(frame)
    except SchemaErrors as err:
        table = violations_table(err)
        print(f"Входной файл не прошёл проверку: {len(table)} нарушений")
        print(table.head(20).to_string(index=False))
        raise SystemExit(1) from err

    predictions = predict_frame(model, features, frame)

    out = frame[["url"]].copy() if "url" in frame.columns else pd.DataFrame()
    out["predicted_shares"] = predictions.round(0).astype(int)
    out.to_csv(ensure_parent(args.output), index=False)
    log.info("модель: %s; предсказано %d строк -> %s", source, len(out), args.output)


if __name__ == "__main__":
    main()
