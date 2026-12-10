"""Признаки: убираем url и целевую колонку, остальное — числовые признаки.

build_features() — единственное место, где строится матрица признаков. Её же
вызывает пакетное предсказание (src/predict.py) и HTTP-интерфейс (src/api.py),
поэтому обучение и предсказание не могут разойтись.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

TARGET = "shares"
DROP = {"url"}


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Убирает url и целевую колонку; порядок остальных колонок сохраняется."""
    drop = [c for c in frame.columns if c in DROP or c == TARGET]
    return frame.drop(columns=drop)


def check_features(frame: pd.DataFrame, name: str) -> None:
    """Признаки обязаны быть числовыми и без пропусков."""
    non_num = [c for c in frame.columns if not pd.api.types.is_numeric_dtype(frame[c])]
    if non_num:
        raise ValueError(f"{name}: нечисловые признаки {non_num}")
    if frame.isna().any().any():
        raise ValueError(f"{name}: пропуски недопустимы.")


def featurize(
    processed_dir: str = "data/processed",
    features_dir: str = "data/features",
) -> None:
    proc = Path(processed_dir)
    feat = Path(features_dir)
    feat.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(proc / "train.csv")
    test = pd.read_csv(proc / "test.csv")

    if TARGET not in train.columns or TARGET not in test.columns:
        raise ValueError("Целевая колонка shares отсутствует.")

    x_train, x_test = build_features(train), build_features(test)
    if list(x_train.columns) != list(x_test.columns):
        raise ValueError("Наборы признаков train и test не совпадают.")

    check_features(x_train, "X_train")
    check_features(x_test, "X_test")

    x_train.to_csv(feat / "X_train.csv", index=False)
    x_test.to_csv(feat / "X_test.csv", index=False)
    train[TARGET].to_frame().to_csv(feat / "y_train.csv", index=False)
    test[TARGET].to_frame().to_csv(feat / "y_test.csv", index=False)

    print(f"Признаков: {x_train.shape[1]}")
    print(f"X_train {x_train.shape} | X_test {x_test.shape}")


if __name__ == "__main__":
    featurize()
