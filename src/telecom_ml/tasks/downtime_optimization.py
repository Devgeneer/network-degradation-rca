"""Ограниченный эксперимент v2, не изменяющий прогнозный MVP v1."""

from datetime import datetime
from typing import Any

import numpy as np
import polars as pl

from telecom_ml.tasks.downtime_features import FEATURE_COLUMNS
from telecom_ml.tasks.downtime_model import KEY_COLUMNS, model_parameters


def confirmed_window(
    frame: pl.DataFrame | pl.LazyFrame, start: datetime, end: datetime
) -> pl.DataFrame | pl.LazyFrame:
    """Только объекты окна с точной целью, подтверждённой к end включительно.

    Фильтра даты прогноза недостаточно: окончание паузы из сентября не должно
    попасть в fit по июлю–августу. Признаки и июньский профиль не меняются.
    """
    if start >= end:
        raise ValueError("Неверные временные границы")
    return frame.filter(
        (pl.col("prediction_time") >= start)
        & (pl.col("prediction_time") < end)
        & pl.col("regression_target_known")
        & pl.col("remaining_duration_min").is_not_null()
        & (pl.col("target_available_time") <= end)
    )


def configurations(seed: int) -> dict[str, dict[str, Any]]:
    """Контроль v1 и ровно четыре заранее заданных конфигурации."""
    control = model_parameters(seed, threads=4)
    result = {"control": control}
    for name, depth, rate, l2 in [
        ("E1", 6, 0.03, 3),
        ("E2", 8, 0.05, 3),
        ("E3", 4, 0.05, 3),
        ("E4", 6, 0.05, 10),
    ]:
        result[name] = {
            **control,
            "depth": depth,
            "learning_rate": rate,
            "l2_leaf_reg": l2,
            "iterations": 1000,
        }
    return result


def hybrid(catboost: np.ndarray, baseline: np.ndarray, alpha: float) -> np.ndarray:
    """Фиксированная смесь прогнозов, без целей и будущей длины эпизода."""
    a, b = np.asarray(catboost, dtype=float), np.asarray(baseline, dtype=float)
    if a.shape != b.shape or not 0 <= alpha <= 1:
        raise ValueError("Неверные размеры или alpha")
    if (
        not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or np.any(a < 0)
        or np.any(b < 0)
    ):
        raise ValueError("Прогнозы должны быть конечными и неотрицательными")
    return alpha * a + (1 - alpha) * b


def keyed_predictions(samples: pl.DataFrame, values: np.ndarray) -> pl.DataFrame:
    """Проверенный ключевой контракт, сохраняющий строки с неизвестными целями."""
    values = np.asarray(values, dtype=float)
    if (
        len(values) != samples.height
        or not np.isfinite(values).all()
        or np.any(values < 0)
    ):
        raise ValueError("Некорректные прогнозы")
    keys = samples.select(KEY_COLUMNS)
    if keys.unique().height != keys.height or keys.null_count().sum_horizontal().item():
        raise ValueError("Неуникальные или пустые ключи")
    return keys.with_columns(pl.Series("predicted_remaining_min", values))


def feature_frame(samples: pl.DataFrame) -> pl.DataFrame:
    """Только принятый allowlist; служебные поля остаются вне матрицы модели."""
    return samples.select(FEATURE_COLUMNS)
