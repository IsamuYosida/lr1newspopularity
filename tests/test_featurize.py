"""Проверки подготовки признаков и разбиения по времени."""

from __future__ import annotations

import pandas as pd
import pytest

from src.featurize import TARGET, build_features, featurize
from src.prepare import split_by_time
from src.schema import FEATURES


def test_target_and_url_are_not_features(raw_frame: pd.DataFrame) -> None:
    """Целевая колонка в признаках — это «модель с R² = 0.99» на утечке."""
    built = build_features(raw_frame)
    assert TARGET not in built.columns
    assert "url" not in built.columns
    assert list(built.columns) == list(FEATURES)


def test_build_features_keeps_original_frame_intact(raw_frame: pd.DataFrame) -> None:
    before = list(raw_frame.columns)
    build_features(raw_frame)
    assert list(raw_frame.columns) == before


def _write_processed(directory, train: pd.DataFrame, test: pd.DataFrame) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    train.to_csv(directory / "train.csv", index=False)
    test.to_csv(directory / "test.csv", index=False)


def test_featurize_writes_aligned_matrices(tmp_path, make_raw) -> None:
    train, test = make_raw(6, seed=1), make_raw(4, seed=2)
    _write_processed(tmp_path / "proc", train, test)

    featurize(str(tmp_path / "proc"), str(tmp_path / "feat"))

    x_train = pd.read_csv(tmp_path / "feat" / "X_train.csv")
    y_train = pd.read_csv(tmp_path / "feat" / "y_train.csv")
    x_test = pd.read_csv(tmp_path / "feat" / "X_test.csv")
    assert len(x_train) == len(y_train) == 6
    assert list(x_train.columns) == list(x_test.columns)
    assert TARGET not in x_train.columns


def test_featurize_rejects_mismatched_train_and_test(tmp_path, make_raw) -> None:
    train, test = make_raw(6), make_raw(4).drop(columns=["LDA_00"])
    _write_processed(tmp_path / "proc", train, test)
    with pytest.raises(ValueError, match="не совпадают"):
        featurize(str(tmp_path / "proc"), str(tmp_path / "feat"))


def test_featurize_rejects_non_numeric_feature(tmp_path, make_raw) -> None:
    train, test = make_raw(6), make_raw(4)
    train["channel"] = "tech"
    test["channel"] = "tech"
    _write_processed(tmp_path / "proc", train, test)
    with pytest.raises(ValueError, match="нечисловые"):
        featurize(str(tmp_path / "proc"), str(tmp_path / "feat"))


def test_featurize_rejects_missing_values(tmp_path, make_raw) -> None:
    train, test = make_raw(6), make_raw(4)
    train.loc[0, "num_hrefs"] = float("nan")
    _write_processed(tmp_path / "proc", train, test)
    with pytest.raises(ValueError, match="пропуски"):
        featurize(str(tmp_path / "proc"), str(tmp_path / "feat"))


def test_time_split_keeps_order(make_raw) -> None:
    """Тест — самые новые статьи: у них timedelta меньше, чем у любой из train."""
    train, test = split_by_time(make_raw(40), test_fraction=0.25)
    assert train["timedelta"].min() > test["timedelta"].max()
    assert len(train) + len(test) == 40


def test_time_split_keeps_equal_timedelta_together(make_raw) -> None:
    """Статьи с одинаковым timedelta не должны делиться между train и test."""
    frame = make_raw(40)
    frame["timedelta"] = [float(10 * (1 + i // 4)) for i in range(40)]
    train, test = split_by_time(frame, test_fraction=0.3)
    assert set(train["timedelta"]).isdisjoint(set(test["timedelta"]))
