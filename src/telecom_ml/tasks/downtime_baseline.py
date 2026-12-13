"""Статистические пороги и медианные baseline; обучение ML отсутствует."""

from datetime import datetime
from typing import cast

import numpy as np
import polars as pl

from telecom_ml.tasks.downtime_features import FEATURE_COLUMNS

MIN_EPISODES = 50
BASELINE_LEVELS = (
    ("station_context", ("station_id", "elapsed_min", "prediction_is_night")),
    ("station", ("station_id", "elapsed_min")),
    ("group_context", ("station_group", "elapsed_min", "prediction_is_night")),
    ("group", ("station_group", "elapsed_min")),
    ("global", ("elapsed_min",)),
)


def km_quantile(durations: np.ndarray, events: np.ndarray, q: float) -> float | None:
    """Первое время с F(t)>=q; при неидентифицируемом хвосте — None.

    В совпадающее время события учитываются до удаления цензурированных из риска.
    Длительности цензурированных — нижние границы, не точные окончания.
    """
    durations, events = np.asarray(durations), np.asarray(events, dtype=bool)
    if not 0 < q < 1 or len(durations) != len(events) or np.any(durations < 0):
        raise ValueError("Неверные данные или квантиль KM")
    if not len(durations):
        return None
    _, index, count = np.unique(durations, return_inverse=True, return_counts=True)
    times = np.unique(durations)
    deaths = np.bincount(index, weights=events, minlength=len(times))
    risk = len(durations) - np.r_[0, np.cumsum(count[:-1])]
    survival = np.cumprod(1 - deaths / risk)
    crossed = np.flatnonzero(survival <= 1 - q + 1e-12)
    return float(times[crossed[0]]) if len(crossed) else None


def fit_detector(
    warmup_episodes: pl.DataFrame,
    catalog: pl.DataFrame,
    min_episodes: int = MIN_EPISODES,
) -> pl.DataFrame:
    """Иерархия: БС×начало день/ночь → БС → группа×контекст → группа → сеть.

    catalog содержит июньскую station_group. На вход подаются только июньские
    эпизоды; этот контракт обеспечивается построением среза Warm-up в ноутбуке.
    """
    if min_episodes < 1:
        raise ValueError("Минимум истории должен быть положительным")
    ep = warmup_episodes.filter(~pl.col("left_censored")).join(catalog, on="station_id")
    keys_list = [
        ("station_id", "is_night"),
        ("station_id",),
        ("station_group", "is_night"),
        ("station_group",),
        (),
    ]
    sources = ["station_context", "station", "group_context", "group", "network"]
    lookups = []
    for keys in keys_list:
        parts = ep.partition_by(list(keys), as_dict=True) if keys else {(): ep}
        lookup = {}
        for key, part in parts.items():
            count = part["episode_id"].n_unique()
            lookup[key] = (
                count,
                *[
                    km_quantile(
                        part["observed_duration_min"].to_numpy(),
                        (~part["right_censored"]).to_numpy(),
                        q,
                    )
                    if count >= min_episodes
                    else None
                    for q in [0.90, 0.95]
                ],
            )
        lookups.append(lookup)
    rows = []
    for station, group in catalog.select("station_id", "station_group").iter_rows():
        for night in [False, True]:
            row = {"station_id": station, "start_is_night": night}
            lookup_keys = [(station, night), (station,), (group, night), (group,), ()]
            for position, label in [(1, "p90"), (2, "p95")]:
                threshold, source, count = None, "unavailable", 0
                for table, key, src in zip(lookups, lookup_keys, sources, strict=True):
                    result = table.get(key)
                    if result is not None and result[position] is not None:
                        count = int(cast(int, result[0]))
                        threshold, source = result[position], src
                        break
                row[f"threshold_{label}"] = threshold
                row[f"source_{label}"] = source
                row[f"history_n_{label}"] = count
            rows.append(row)
    return pl.DataFrame(
        rows,
        schema_overrides={
            "station_id": pl.Int64,
            "threshold_p90": pl.Float64,
            "threshold_p95": pl.Float64,
        },
    )


def _features_only(features: pl.DataFrame) -> None:
    forbidden = set(features.columns) - set(FEATURE_COLUMNS)
    if forbidden:
        raise ValueError(
            f"Запрещённые поля во входе прогнозирования: {sorted(forbidden)}"
        )


def detect(features: pl.DataFrame, thresholds: pl.DataFrame) -> pl.DataFrame:
    """Строгое превышение порога, неизвестный порог даёт null, не False."""
    _features_only(features)
    f = features.with_columns(
        ((pl.col("start_hour") >= 22) | (pl.col("start_hour") < 6)).alias(
            "start_is_night"
        )
    )
    return f.join(
        thresholds,
        on=["station_id", "start_is_night"],
        how="left",
        maintain_order="left",
    ).select(
        *[c for c in thresholds.columns if c not in ["station_id", "start_is_night"]],
        (pl.col("elapsed_min") > pl.col("threshold_p90")).alias("anomaly_p90"),
        (pl.col("elapsed_min") > pl.col("threshold_p95")).alias("anomaly_p95"),
    )


def fit_baselines(
    train: pl.DataFrame, min_episodes: int = MIN_EPISODES
) -> pl.DataFrame:
    """Условные медианы только известных целей Train, с n строк и эпизодов."""
    if min_episodes < 1:
        raise ValueError("Минимум истории должен быть положительным")
    if "split" in train.columns and train.filter(pl.col("split") != "train").height:
        raise ValueError("Статистики baseline допускают только Train")
    known = train.filter(pl.col("remaining_duration_min").is_not_null())
    if "regression_target_known" in train.columns:
        known = known.filter(pl.col("regression_target_known"))
    tables = []
    for level, keys in BASELINE_LEVELS:
        table = (
            known.group_by(list(keys))
            .agg(
                pl.col("remaining_duration_min").median().alias("prediction"),
                pl.len().alias("n_rows"),
                pl.col("episode_id").n_unique().alias("n_episodes"),
            )
            .filter(pl.col("n_episodes") >= (1 if level == "global" else min_episodes))
        )
        tables.append(table.with_columns(pl.lit(level).alias("level")))
    return pl.concat(tables, how="diagonal_relaxed").sort(
        "level",
        "elapsed_min",
        "station_id",
        "station_group",
        "prediction_is_night",
        nulls_last=True,
    )


def predict_baselines(features: pl.DataFrame, statistics: pl.DataFrame) -> pl.DataFrame:
    """B0 возраст; B1 группа×возраст; B2 БС×возраст×ночь с fallback.

    Для невиданного возраста — ближайший меньший доступный возраст Train.
    Ниже минимального возраста прогноз отсутствует. Нули не подставляются.
    """
    _features_only(features)
    f = features.select(
        "station_id", "station_group", "elapsed_min", "prediction_is_night"
    )
    global_stat = statistics.filter(pl.col("level") == "global").sort("elapsed_min")
    available = global_stat["elapsed_min"].to_numpy()
    ages = features["elapsed_min"].unique().sort().to_numpy()
    positions = np.searchsorted(available, ages, side="right") - 1
    age_map = pl.DataFrame(
        {
            "elapsed_min": ages,
            "lookup_age": [int(available[p]) if p >= 0 else None for p in positions],
        },
        schema_overrides={"lookup_age": pl.Int64},
    )
    f = (
        f.join(age_map, on="elapsed_min", how="left", maintain_order="left")
        .join(
            global_stat.select(
                pl.col("elapsed_min").alias("lookup_age"),
                pl.col("prediction").alias("B0"),
                "n_episodes",
            ),
            on="lookup_age",
            how="left",
            maintain_order="left",
        )
        .with_columns(
            pl.when(pl.col("B0").is_null())
            .then(pl.lit("unavailable"))
            .when(pl.col("lookup_age") == pl.col("elapsed_min"))
            .then(pl.lit("global_age"))
            .otherwise(pl.lit("global_lower_age"))
            .alias("B0_source")
        )
    )
    for level, keys in BASELINE_LEVELS[:-1]:
        table = statistics.filter(pl.col("level") == level).select(
            *keys, pl.col("prediction").alias(level)
        )
        f = f.join(table, on=list(keys), how="left", maintain_order="left")
    f = f.with_columns(
        pl.coalesce("group", "B0").alias("B1"),
        pl.when(pl.col("group").is_not_null())
        .then(pl.lit("group"))
        .otherwise(pl.col("B0_source"))
        .alias("B1_source"),
        pl.coalesce("station_context", "station", "group_context", "group", "B0").alias(
            "B2"
        ),
        pl.when(pl.col("station_context").is_not_null())
        .then(pl.lit("station_context"))
        .when(pl.col("station").is_not_null())
        .then(pl.lit("station"))
        .when(pl.col("group_context").is_not_null())
        .then(pl.lit("group_context"))
        .when(pl.col("group").is_not_null())
        .then(pl.lit("group"))
        .otherwise(pl.col("B0_source"))
        .alias("B2_source"),
    )
    return f.select("B0", "B1", "B2", "B0_source", "B1_source", "B2_source")


def evaluation_affected(
    frame: pl.DataFrame, blackout_start: datetime, blackout_end: datetime
) -> pl.Series:
    """Ретроспективная маска: пауза, цель, подтверждение, недавняя история и t.

    Интервалы полуоткрытые. Пустая цель [t,t) не пересекается ни с чем;
    окно подтверждения [observed_end,target_available_time) проверяется отдельно.
    """

    def overlap(a: pl.Expr, b: pl.Expr) -> pl.Expr:
        return ((a < b) & (a < blackout_end) & (b > blackout_start)).fill_null(False)

    t, end = pl.col("prediction_time"), pl.col("observed_end")
    expression = (
        ((t >= blackout_start) & (t < blackout_end))
        | overlap(pl.col("silence_start"), end)
        | overlap(t, end)
        | overlap(end, pl.col("target_available_time"))
        | overlap(t - pl.duration(minutes=pl.col("history_bins_7d") * 15), t)
    )
    return frame.select(expression.alias("evaluation_affected"))["evaluation_affected"]


def regression_metrics(
    frame: pl.DataFrame, prediction: str
) -> dict[str, float | int | None]:
    """Покрытие среди известных целей и ошибки; эпизоды имеют равный вес."""
    known = frame.filter(pl.col("remaining_duration_min").is_not_null())
    valid = known.filter(pl.col(prediction).is_not_null())
    if not valid.height:
        return {
            "n": 0,
            "coverage": 0.0,
            "mae": None,
            "medae": None,
            "rmse": None,
            "episode_mae": None,
        }
    errors = valid.select(
        "episode_id",
        (pl.col(prediction) - pl.col("remaining_duration_min")).abs().alias("error"),
    )
    return {
        "n": valid.height,
        "coverage": valid.height / known.height,
        "mae": cast(float, errors["error"].mean()),
        "medae": cast(float, errors["error"].median()),
        "rmse": float(np.sqrt(cast(float, (errors["error"] ** 2).mean()))),
        "episode_mae": cast(
            float,
            errors.group_by("episode_id").agg(pl.col("error").mean())["error"].mean(),
        ),
    }
