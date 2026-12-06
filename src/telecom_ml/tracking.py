"""Сохранение JSON-метрик и воспроизводимое создание исследований Optuna."""

import json
import math
import numbers
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    import optuna

type MetricValue = int | float | np.integer[Any] | np.floating[Any]


def _normalize_metrics(
    metrics: Mapping[str, MetricValue],
) -> dict[str, int | float]:
    normalized: dict[str, int | float] = {}
    for key, value in metrics.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"Некорректное имя метрики: {key!r}")
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(
                f"Метрика {key!r} должна быть числом, получен bool: {value!r}"
            )
        if isinstance(value, numbers.Integral):
            normalized[key] = int(value)
        elif isinstance(value, numbers.Real):
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError(
                    f"Метрика {key!r} содержит недопустимое значение {value!r} "
                    "(NaN/Inf запрещены)"
                )
            normalized[key] = numeric
        else:
            raise ValueError(
                f"Метрика {key!r} должна быть int или float, "
                f"получен {type(value).__name__}"
            )
    return normalized


def save_metrics(
    metrics: Mapping[str, MetricValue],
    output_path: Path,
) -> dict[str, int | float]:
    normalized = _normalize_metrics(metrics)
    payload = (
        json.dumps(normalized, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".metrics-", dir=output_path.parent
    ) as tmp_dir:
        tmp_file = Path(tmp_dir) / output_path.name
        tmp_file.write_text(payload, encoding="utf-8")
        tmp_file.replace(output_path)
    return normalized


def create_optuna_study(
    study_name: str,
    direction: Literal["minimize", "maximize"] = "minimize",
    seed: int = 42,
    storage_path: Path | None = None,
) -> "optuna.Study":
    import optuna

    if direction not in ("minimize", "maximize"):
        raise ValueError(
            f"direction должен быть 'minimize' или 'maximize', получено {direction!r}"
        )
    storage: str | None = None
    if storage_path is not None:
        storage_path.parent.mkdir(parents=True, exist_ok=True)
        storage = f"sqlite:///{storage_path}"
    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner()
    return optuna.create_study(
        study_name=study_name,
        direction=direction,
        sampler=sampler,
        pruner=pruner,
        storage=storage,
        load_if_exists=storage is not None,
    )
