"""Проверки схемы исходных данных и валидации на входе пайплайна."""

from __future__ import annotations

import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from src.prepare import prepare_data
from src.schema import validate_features, validate_raw, violations_table


def test_valid_frame_passes(raw_frame: pd.DataFrame) -> None:
    assert len(validate_raw(raw_frame)) == len(raw_frame) + 1


def test_binary_flag_out_of_range_is_rejected(raw_frame: pd.DataFrame) -> None:
    raw_frame.loc[0, "weekday_is_monday"] = 2.0
    with pytest.raises(SchemaErrors):
        validate_raw(raw_frame)


def test_share_of_words_out_of_range_is_rejected(raw_frame: pd.DataFrame) -> None:
    raw_frame.loc[1, "LDA_00"] = 1.7
    with pytest.raises(SchemaErrors):
        validate_raw(raw_frame)


def test_negative_target_is_rejected(raw_frame: pd.DataFrame) -> None:
    raw_frame.loc[1, "shares"] = -5
    with pytest.raises(SchemaErrors):
        validate_raw(raw_frame)


def test_missing_value_is_rejected(raw_frame: pd.DataFrame) -> None:
    raw_frame.loc[2, "n_tokens_title"] = float("nan")
    with pytest.raises(SchemaErrors):
        validate_raw(raw_frame)


def test_missing_column_is_rejected(raw_frame: pd.DataFrame) -> None:
    with pytest.raises(SchemaErrors):
        validate_raw(raw_frame.drop(columns=["LDA_00"]))


def test_non_numeric_value_is_rejected(raw_frame: pd.DataFrame) -> None:
    raw_frame["n_tokens_content"] = raw_frame["n_tokens_content"].astype(object)
    raw_frame.loc[0, "n_tokens_content"] = "много"
    with pytest.raises(SchemaErrors):
        validate_raw(raw_frame)


def test_lazy_validation_collects_every_violation(raw_frame: pd.DataFrame) -> None:
    """lazy=True: три испорченные ячейки — три записи в отчёте, а не одна."""
    raw_frame.loc[0, "weekday_is_monday"] = 2.0
    raw_frame.loc[1, "shares"] = -7
    raw_frame.loc[2, "LDA_01"] = -0.3
    with pytest.raises(SchemaErrors) as caught:
        validate_raw(raw_frame)
    table = violations_table(caught.value)
    assert {"weekday_is_monday", "shares", "LDA_01"} <= set(table["column"])
    assert len(table) >= 3


def test_features_schema_does_not_require_target(raw_frame: pd.DataFrame) -> None:
    """На вход предсказания приходят признаки без shares и url."""
    validate_features(raw_frame.drop(columns=["shares", "url"]))


def test_prepare_stops_on_invalid_data_before_writing(tmp_path, raw_frame) -> None:
    """Проверка стоит в начале prepare: на испорченных данных ничего не пишется."""
    raw_frame.loc[0, "shares"] = -1
    csv = tmp_path / "raw.csv"
    raw_frame.to_csv(csv, index=False)
    params = tmp_path / "params.yaml"
    params.write_text("prepare:\n  test_fraction: 0.25\n", encoding="utf-8")
    out = tmp_path / "processed"

    with pytest.raises(SchemaErrors):
        prepare_data(str(csv), str(out), str(params))
    assert not out.exists()
