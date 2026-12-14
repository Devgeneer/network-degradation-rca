"""Регрессия остатка тишины и независимый интерфейс прогнозов, без Early Warning."""

import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import catboost
import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostRegressor, Pool

from telecom_ml.tasks.downtime_baseline import evaluation_affected
from telecom_ml.tasks.downtime_features import FEATURE_COLUMNS

CAT_COLUMNS = ("station_id", "station_group", "historical_duration_source")
KEY_COLUMNS = ("station_id", "episode_id", "prediction_time")
FORECAST_COLUMNS = (
    "predicted_remaining_min",
    "B0",
    "B1",
    "B2",
    "B2_source",
    "threshold_p90",
    "threshold_p95",
    "source_p90",
    "source_p95",
    "anomaly_p90",
    "anomaly_p95",
)
EVALUATION_COLUMNS = (
    "remaining_duration_min",
    "regression_target_known",
    "observed_remaining_min",
    "observed_end",
    "target_available_time",
    "continues_60_min",
    "continues_120_min",
    "continues_60_known",
    "continues_120_known",
    "evaluation_affected",
    "prediction_in_blackout",
)


def model_parameters(seed: int, threads: int = 4) -> dict[str, Any]:
    return {
        "loss_function": "MAE",
        "eval_metric": "MAE",
        "iterations": 600,
        "depth": 6,
        "learning_rate": 0.1,
        "early_stopping_rounds": 50,
        "random_seed": seed,
        "task_type": "CPU",
        "thread_count": threads,
        "allow_writing_files": False,
    }


def prepare_features(features: pl.DataFrame) -> pd.DataFrame:
    """Точный allowlist и порядок. Категории — строки, числа/bool — float32.

    Пропуски категорий → __MISSING__, числовые пропуски → NaN. Статистики для
    заполнения не оцениваются ни на Train, ни на Validation.
    """
    if set(features.columns) != set(FEATURE_COLUMNS):
        raise ValueError(
            "Модель должна получать ровно FEATURE_COLUMNS, без целей и служебных полей"
        )
    frame = features.select(
        [
            pl.col(c).cast(pl.String).fill_null("__MISSING__")
            if c in CAT_COLUMNS
            else pl.col(c).cast(pl.Float32)
            for c in FEATURE_COLUMNS
        ]
    ).to_pandas()
    return frame.loc[:, list(FEATURE_COLUMNS)]


def known_rows(frame: pl.DataFrame) -> pl.DataFrame:
    """Неизвестные/неподтверждённые цели исключаются только из fit/eval, не predict."""
    known = frame.filter(
        pl.col("regression_target_known")
        & pl.col("remaining_duration_min").is_not_null()
    )
    if known.filter(
        (pl.col("remaining_duration_min") < 0)
        | ~pl.col("remaining_duration_min").is_finite()
    ).height:
        raise ValueError("Некорректная известная цель")
    return known


def predict_remaining(model: CatBoostRegressor, features: pl.DataFrame) -> np.ndarray:
    values = np.asarray(model.predict(prepare_features(features)), dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Модель вернула неконечные прогнозы")
    return np.maximum(values, 0)


def fit_or_load(
    train: pl.DataFrame,
    validation: pl.DataFrame,
    directory: Path,
    params: dict[str, Any],
    input_fingerprints: dict[str, str],
) -> tuple[CatBoostRegressor, dict[str, Any]]:
    """Совместимый кэш: параметры, данные, версия CatBoost и код предобработки.

    Отсутствующий кэш обучается; неполный или устаревший — ошибка, не молчаливое
    переиспользование/перезапись. Отпечатки вычисляются в текущем окружении.
    """
    model_path = directory / "catboost_remaining_duration.cbm"
    metadata_path = directory / "catboost_metadata.json"
    signature = {
        "params": params,
        "features": list(FEATURE_COLUMNS),
        "categories": list(CAT_COLUMNS),
        "preprocessing": (
            "categorical-string-missing; numeric-float32-NaN; output-max0-v1"
        ),
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_fingerprints": input_fingerprints,
        "catboost_version": catboost.__version__,
    }
    model = CatBoostRegressor(**params)
    if model_path.exists() or metadata_path.exists():
        if not (model_path.exists() and metadata_path.exists()):
            raise ValueError("Неполный комплект модели и метаданных")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["signature"] != signature:
            raise ValueError(
                "Модель устарела: изменились данные, параметры или предобработка"
            )
        if (
            hashlib.sha256(model_path.read_bytes()).hexdigest()
            != metadata["model_sha256"]
        ):
            raise ValueError("Контрольная сумма модели не совпадает")
        model.load_model(str(model_path))
        if model.feature_names_ != list(FEATURE_COLUMNS):
            raise ValueError("Порядок признаков сохранённой модели не совпадает")
        return model, metadata
    train_known, val_known = known_rows(train), known_rows(validation)
    if not train_known.height or not val_known.height:
        raise ValueError("Нет известных целей Train или Validation")
    training_pool = Pool(
        prepare_features(train_known.select(FEATURE_COLUMNS)),
        label=train_known["remaining_duration_min"].to_numpy(),
        cat_features=list(CAT_COLUMNS),
    )
    validation_pool = Pool(
        prepare_features(val_known.select(FEATURE_COLUMNS)),
        label=val_known["remaining_duration_min"].to_numpy(),
        cat_features=list(CAT_COLUMNS),
    )
    started = perf_counter()
    model.fit(training_pool, eval_set=validation_pool, use_best_model=True, verbose=50)
    metadata = {
        "signature": signature,
        "training_seconds": perf_counter() - started,
        "train_rows": train_known.height,
        "validation_rows": val_known.height,
        "best_iteration": model.get_best_iteration(),
        "tree_count": model.tree_count_,
        "evals_result": model.get_evals_result(),
    }
    directory.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))
    metadata["model_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return model, metadata


def assemble_predictions(
    samples: pl.DataFrame,
    baselines: pl.DataFrame,
    predictions: pl.DataFrame,
    blackout_start: Any,
    blackout_end: Any,
) -> pl.DataFrame:
    """Стабильный табличный интерфейс: прогнозы и отдельные поля оценки.

    Все соединения 1:1 по проверенным ключам; неизвестные цели не фильтруются.
    Предсказанный остаток не является вероятностью события.
    """
    for frame in (samples, baselines, predictions):
        if frame.select(KEY_COLUMNS).null_count().sum_horizontal().item() != 0:
            raise ValueError("Пустые ключи прогнозных объектов")
        if frame.unique(subset=KEY_COLUMNS).height != frame.height:
            raise ValueError("Неуникальные ключи прогнозных объектов")
    for frame in (baselines, predictions):
        if (
            frame.height != samples.height
            or samples.select(KEY_COLUMNS)
            .join(frame.select(KEY_COLUMNS), on=list(KEY_COLUMNS), how="anti")
            .height
        ):
            raise ValueError("Набор прогнозных объектов не совпадает")
    base_columns = [c for c in FORECAST_COLUMNS if c != "predicted_remaining_min"]
    result = (
        samples.join(
            baselines.select(*KEY_COLUMNS, *base_columns),
            on=list(KEY_COLUMNS),
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        .join(
            predictions.select(*KEY_COLUMNS, "predicted_remaining_min"),
            on=list(KEY_COLUMNS),
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        .with_columns(evaluation_affected(samples, blackout_start, blackout_end))
    )
    if (
        result["predicted_remaining_min"].null_count()
        or result.filter(
            ~pl.col("predicted_remaining_min").is_finite()
            | (pl.col("predicted_remaining_min") < 0)
        ).height
    ):
        raise ValueError("Некорректный прогноз остатка")
    return result.select(
        "episode_id",
        "station_id",
        "station_group",
        "silence_start",
        "prediction_time",
        "elapsed_min",
        *FORECAST_COLUMNS,
        *EVALUATION_COLUMNS,
    )
