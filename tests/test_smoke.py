"""Smoke-тесты: модули на месте, метрики содержат нужные ключи."""

import json
from pathlib import Path

import pytest


def test_src_modules_exist():
    for mod in (
        "prepare",
        "featurize",
        "train",
        "evaluate",
        "schema",
        "predict",
        "api",
    ):
        assert Path(f"src/{mod}.py").exists(), f"нет src/{mod}.py"


def test_metrics_file_has_keys():
    path = Path("reports/metrics.json")
    if not path.exists():
        pytest.skip("метрик ещё нет: сначала dvc repro")
    metrics = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "model_mae",
        "model_rmse",
        "model_r2",
        "baseline_mae",
        "baseline_rmse",
        "baseline_r2",
    }
    assert expected <= set(metrics)
