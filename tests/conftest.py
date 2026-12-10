"""Общие фикстуры: корректный срез исходных данных и маленькая модель.

Данные строятся из тех же диапазонов, что и схема (src/schema.py), поэтому
любая правка схемы сразу видна в тестах. Обученная модель из пайплайна для
тестов не нужна: на чистой машине без данных они должны проходить.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor

from src.schema import BINARY_FEATURES, FEATURES, NUMERIC_RANGES, TARGET, URL


@pytest.fixture
def make_raw() -> Callable[..., pd.DataFrame]:
    """Фабрика исходных таблиц: n строк, все колонки, значения в допуске схемы."""

    def _make(n: int = 8, seed: int = 0) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        data: dict[str, object] = {URL: [f"http://mashable.com/a{i}" for i in range(n)]}
        for name, (low, high) in NUMERIC_RANGES.items():
            low = 0.0 if low is None else float(low)
            high = low + 100.0 if high is None else float(high)
            data[name] = low + (high - low) * rng.random(n)
        # timedelta — различные значения, по убыванию: первая строка самая старая
        data["timedelta"] = np.arange(n, 0, -1, dtype=float) * 10
        for name in BINARY_FEATURES:
            data[name] = rng.integers(0, 2, n).astype(float)
        data[TARGET] = rng.integers(1, 5000, n)
        return pd.DataFrame(data)

    return _make


@pytest.fixture
def raw_frame(make_raw: Callable[..., pd.DataFrame]) -> pd.DataFrame:
    return make_raw(8)


@pytest.fixture
def features_list() -> list[str]:
    """Порядок признаков, в котором модель училась (для тестов — как в схеме)."""
    return list(FEATURES)


@pytest.fixture
def tiny_model(make_raw: Callable[..., pd.DataFrame], features_list: list[str]):
    """Маленькая обученная модель в шкале log1p — замена models/model.joblib."""
    frame = make_raw(60, seed=1)
    model = HistGradientBoostingRegressor(max_iter=5, random_state=0)
    model.fit(frame[features_list], np.log1p(frame[TARGET]))
    return model
