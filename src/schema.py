"""Схема исходных данных Online News Popularity (pandera >= 0.24).

Проверка выполняется на входе этапа prepare, до любой обработки. Нарушение
схемы — это ошибка данных, а не кода, и она должна обнаруживаться сразу, а не
по странной метрике в конце пайплайна.

Диапазоны описаны один раз, в словарях ниже. Из них строится и схема pandera,
и модель запроса HTTP-интерфейса (src/api.py): правила для данных на входе
обучения и на входе сервиса не могут разойтись.

Про выбор границ. Они намеренно не жёстче, чем гарантирует смысл признака:
  * n_unique_tokens, n_non_stop_words, n_non_stop_unique_tokens по смыслу —
    доли, но в выгрузке UCI есть известная аномальная строка со значениями
    больше единицы, поэтому для них проверяется только неотрицательность;
  * kw_* кодируют отсутствие данных значением -1, поэтому нижняя граница -1.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

import pandas as pd
from pandera.errors import SchemaErrors
from pandera.pandas import Check, Column, DataFrameSchema

TARGET = "shares"
URL = "url"

# (минимум, максимум); None — граница не ограничена. Типы в выгрузке — float.
NUMERIC_RANGES: dict[str, tuple[float | None, float | None]] = {
    "timedelta": (0, None),
    "n_tokens_title": (0, None),
    "n_tokens_content": (0, None),
    "n_unique_tokens": (0, None),
    "n_non_stop_words": (0, None),
    "n_non_stop_unique_tokens": (0, None),
    "num_hrefs": (0, None),
    "num_self_hrefs": (0, None),
    "num_imgs": (0, None),
    "num_videos": (0, None),
    "average_token_length": (0, None),
    "num_keywords": (0, 10),
    "kw_min_min": (-1, None),
    "kw_max_min": (-1, None),
    "kw_avg_min": (-1, None),
    "kw_min_max": (-1, None),
    "kw_max_max": (-1, None),
    "kw_avg_max": (-1, None),
    "kw_min_avg": (-1, None),
    "kw_max_avg": (-1, None),
    "kw_avg_avg": (-1, None),
    "self_reference_min_shares": (0, None),
    "self_reference_max_shares": (0, None),
    "self_reference_avg_sharess": (0, None),
    "LDA_00": (0, 1),
    "LDA_01": (0, 1),
    "LDA_02": (0, 1),
    "LDA_03": (0, 1),
    "LDA_04": (0, 1),
    "global_subjectivity": (0, 1),
    "global_sentiment_polarity": (-1, 1),
    "global_rate_positive_words": (0, 1),
    "global_rate_negative_words": (0, 1),
    "rate_positive_words": (0, 1),
    "rate_negative_words": (0, 1),
    "avg_positive_polarity": (0, 1),
    "min_positive_polarity": (0, 1),
    "max_positive_polarity": (0, 1),
    "avg_negative_polarity": (-1, 0),
    "min_negative_polarity": (-1, 0),
    "max_negative_polarity": (-1, 0),
    "title_subjectivity": (0, 1),
    "title_sentiment_polarity": (-1, 1),
    "abs_title_subjectivity": (0, 1),
    "abs_title_sentiment_polarity": (0, 1),
}

# Индикаторы 0/1. В файле они хранятся как float; тип не приводится к int,
# чтобы значение 0.5 не превратилось молча в 0 до проверки.
BINARY_FEATURES: tuple[str, ...] = (
    "data_channel_is_lifestyle",
    "data_channel_is_entertainment",
    "data_channel_is_bus",
    "data_channel_is_socmed",
    "data_channel_is_tech",
    "data_channel_is_world",
    "weekday_is_monday",
    "weekday_is_tuesday",
    "weekday_is_wednesday",
    "weekday_is_thursday",
    "weekday_is_friday",
    "weekday_is_saturday",
    "weekday_is_sunday",
    "is_weekend",
)

FEATURES: tuple[str, ...] = (*NUMERIC_RANGES, *BINARY_FEATURES)


def _numeric_column(low: float | None, high: float | None) -> Column:
    if low is not None and high is not None:
        check = Check.in_range(low, high)
    elif low is not None:
        check = Check.ge(low)
    else:
        check = Check.le(high)
    return Column(float, check, nullable=False)


def _feature_columns() -> dict[str, Column]:
    columns = {
        name: _numeric_column(low, high) for name, (low, high) in NUMERIC_RANGES.items()
    }
    for name in BINARY_FEATURES:
        columns[name] = Column(float, Check.isin([0, 1]), nullable=False)
    return columns


# Признаки без url и целевой переменной: так выглядит вход предсказания.
FEATURE_SCHEMA = DataFrameSchema(
    _feature_columns(),
    strict=False,  # лишние колонки допустимы
    coerce=True,  # типы приводятся, если это возможно без потерь
    name="features",
)

# Исходная таблица: признаки + url + целевая переменная.
RAW_SCHEMA = DataFrameSchema(
    {
        URL: Column(str, Check.str_startswith("http"), nullable=False, coerce=False),
        **_feature_columns(),
        TARGET: Column(int, Check.ge(0), nullable=False),
    },
    strict=False,
    coerce=True,
    name="raw_news",
)


def validate_raw(frame: pd.DataFrame) -> pd.DataFrame:
    """Проверяет исходную таблицу целиком и собирает все нарушения, а не первое.

    При нарушении поднимает pandera.errors.SchemaErrors; таблицу нарушений
    даёт violations_table().
    """
    validated = RAW_SCHEMA.validate(frame, lazy=True)
    non_numeric = [
        c
        for c in validated.columns
        if c != URL and not pd.api.types.is_numeric_dtype(validated[c])
    ]
    if non_numeric:
        raise ValueError(f"Нечисловые колонки: {non_numeric}")
    return validated


def validate_features(frame: pd.DataFrame) -> pd.DataFrame:
    """То же для таблицы без целевой переменной (вход пакетного предсказания)."""
    return FEATURE_SCHEMA.validate(frame, lazy=True)


def violations_table(error: SchemaErrors) -> pd.DataFrame:
    """Нарушения в виде таблицы: колонка, проверка, значение, номер строки."""
    cases = error.failure_cases
    wanted = [
        "schema_context",
        "column",
        "check",
        "check_number",
        "failure_case",
        "index",
    ]
    return cases[[c for c in wanted if c in cases.columns]].reset_index(drop=True)


def main(argv: Sequence[str] | None = None) -> int:
    """python -m src.schema [файл.csv] — проверка файла, код возврата 0/1."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "path",
        nargs="?",
        default="data/external/OnlineNewsPopularity.csv",
        help="CSV для проверки",
    )
    parser.add_argument("--limit", type=int, default=20, help="сколько строк показать")
    args = parser.parse_args(argv)

    raw = pd.read_csv(args.path)
    raw.columns = raw.columns.str.strip()
    try:
        validate_raw(raw)
    except SchemaErrors as err:
        table = violations_table(err)
        print(f"Нарушений схемы: {len(table)} (показано {min(len(table), args.limit)})")
        print(table.head(args.limit).to_string(index=False))
        return 1
    print(f"Схема пройдена: {len(raw)} строк, {raw.shape[1]} колонок")
    return 0


if __name__ == "__main__":
    sys.exit(main())
