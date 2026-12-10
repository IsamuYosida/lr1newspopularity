"""Проверки подготовки данных и результата предсказания."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.predict import predict_frame, prepare_features, to_shares


def test_columns_match_model_order(
    raw_frame: pd.DataFrame, features_list: list[str]
) -> None:
    """Перепутанный порядок колонок на входе не должен сдвигать признаки."""
    shuffled = raw_frame[list(reversed(raw_frame.columns))]
    prepared = prepare_features(shuffled, features_list)
    assert list(prepared.columns) == features_list
    pd.testing.assert_series_equal(
        prepared["num_hrefs"], raw_frame["num_hrefs"], check_names=False
    )


def test_missing_feature_becomes_empty_column(
    raw_frame: pd.DataFrame, features_list: list[str]
) -> None:
    prepared = prepare_features(raw_frame, [*features_list, "unknown_feature"])
    assert prepared["unknown_feature"].isna().all()
    assert list(prepared.columns)[:-1] == features_list


def test_extra_columns_are_dropped(
    raw_frame: pd.DataFrame, features_list: list[str]
) -> None:
    prepared = prepare_features(raw_frame, features_list)
    assert "shares" not in prepared.columns
    assert "url" not in prepared.columns


def test_to_shares_inverts_log1p_and_clips_negative() -> None:
    """Забытый expm1 дал бы «репосты» порядка 7 вместо тысяч; минус — до нуля."""
    restored = to_shares(np.log1p([0, 10, 1500]))
    np.testing.assert_allclose(restored, [0, 10, 1500])
    assert to_shares([-3.0])[0] == 0.0


def test_predict_frame_returns_non_negative_number_per_row(
    raw_frame: pd.DataFrame, tiny_model, features_list: list[str]
) -> None:
    predictions = predict_frame(tiny_model, features_list, raw_frame)
    assert predictions.shape == (len(raw_frame),)
    assert (predictions >= 0).all()
    assert np.isfinite(predictions).all()
