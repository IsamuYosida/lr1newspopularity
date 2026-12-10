"""Вспомогательные функции: параметры, пути, журнал."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml


def load_params(path: str | Path = "params.yaml") -> dict[str, Any]:
    """Читает params.yaml целиком."""
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def ensure_parent(path: str | Path) -> Path:
    """Создаёт родительскую папку файла и возвращает путь."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def get_logger(name: str) -> logging.Logger:
    """Журнал с единым форматом; повторные вызовы не плодят обработчики."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger
