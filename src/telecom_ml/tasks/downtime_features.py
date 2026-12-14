"""Причинные прогнозные объекты тишины без обучения модели.

События предполагаются доступными своевременно. В t известны окна [origin, t).
Цели размечаются отдельно, только по информации, подтверждённой к концу сплита.
"""

from datetime import datetime
from typing import Any

import numpy as np
import polars as pl

from telecom_ml.tasks.downtime import ActivityMatrices, extract_silence_episodes

# Фиксированное расписание, не подбираемое по Validation.
PREDICTION_AGES_MIN = (15, 30, 60, 120, 240, 480, 720, 1440)
DAILY_REPEAT_MIN = 1440

FEATURE_COLUMNS = (
    "station_id",
    "elapsed_min",
    "prediction_hour",
    "prediction_dayofweek",
    "prediction_is_night",
    "prediction_is_weekend",
    "start_hour",
    "start_dayofweek",
    "historical_activity_share",
    "historical_start_share",
    "station_group",
    "historical_episode_count",
    "historical_median_duration",
    "historical_p90_duration",
    "has_historical_profile",
    "historical_fallback",
    "historical_duration_source",
    "activity_share_24h",
    "activity_share_7d",
    "start_share_24h",
    "start_share_7d",
    "history_bins_24h",
    "history_bins_7d",
)
TARGET_COLUMNS = ("remaining_duration_min", "continues_60_min", "continues_120_min")
SERVICE_COLUMNS = (
    "episode_id",
    "prediction_time",
    "silence_start",
    "split",
    "observed_end",
    "observed_remaining_min",
    "regression_target_known",
    "target_available_time",
    "continues_60_known",
    "continues_120_known",
    "prediction_in_blackout",
    "observed_interval_overlaps_blackout",
    "target_interval_overlaps_blackout",
    "history_7d_overlaps_blackout",
)


def _index(time: datetime, origin: datetime) -> int:
    if time.tzinfo is not None or origin.tzinfo is not None:
        raise ValueError("Ожидается время без часового пояса")
    seconds = (time - origin).total_seconds()
    if seconds < 0 or seconds % 900:
        raise ValueError("Граница должна соответствовать сетке 15 минут")
    return int(seconds // 900)


def _validate(matrices: ActivityMatrices) -> None:
    if matrices.activity.dtype != np.bool_ or matrices.has_start.dtype != np.bool_:
        raise ValueError("Ожидаются булевы матрицы")
    if matrices.activity.shape != matrices.has_start.shape:
        raise ValueError("Несовпадение формы матриц")
    if matrices.activity.shape[0] != len(matrices.station_ids):
        raise ValueError("Несовпадение справочника и строк")
    if len(np.unique(matrices.station_ids)) != len(matrices.station_ids):
        raise ValueError("Повторяющиеся станции")


def make_warmup_profile(
    matrices: ActivityMatrices, origin: datetime, warmup_end: datetime
) -> pl.DataFrame:
    """Статический профиль исключительно по окнам до warmup_end.

    Наличие профиля означает хотя бы одно активное окно. Длительности берутся
    из полных пауз с известным началом и подтверждённым окончанием в Warm-up.
    При отсутствии хотя бы одной такой паузы: группа, затем сеть, затем null.
    Малые ненулевые объёмы не скрываются: их надёжность предстоит оценивать.
    """
    _validate(matrices)
    n = _index(warmup_end, origin)
    if not 0 < n <= matrices.activity.shape[1]:
        raise ValueError("Неверная граница Warm-up")
    activity = matrices.activity[:, :n]
    starts = matrices.has_start[:, :n]
    act_share = activity.mean(axis=1)
    start_share = starts.mean(axis=1)
    has_profile = activity.any(axis=1)
    seen_start = start_share > 0
    low, high = (
        np.quantile(start_share[seen_start], [0.25, 0.75])
        if seen_start.any()
        else (0.0, 0.0)
    )
    groups = np.select(
        [~has_profile, start_share <= low, start_share >= high],
        ["Без истории", "Редкие", "Активные"],
        default="Средние",
    )
    base = pl.DataFrame(
        {
            "station_id": matrices.station_ids,
            "station_group": groups,
            "historical_activity_share": act_share,
            "historical_start_share": start_share,
            "has_historical_profile": has_profile,
        }
    )
    ep = extract_silence_episodes(activity, matrices.station_ids, origin, warmup_end)
    complete = ep.filter(~pl.col("left_censored") & ~pl.col("right_censored"))
    stat = complete.group_by("station_id").agg(
        pl.len().alias("historical_episode_count"),
        pl.col("duration_min").median().alias("own_median"),
        pl.col("duration_min").quantile(0.9, interpolation="linear").alias("own_p90"),
    )
    group_stat = (
        complete.join(base.select("station_id", "station_group"), on="station_id")
        .group_by("station_group")
        .agg(
            pl.col("duration_min").median().alias("group_median"),
            pl.col("duration_min")
            .quantile(0.9, interpolation="linear")
            .alias("group_p90"),
        )
    )
    network_median = complete["duration_min"].median()
    network_p90 = complete["duration_min"].quantile(0.9, interpolation="linear")
    return (
        base.join(stat, on="station_id", how="left")
        .join(group_stat, on="station_group", how="left")
        .with_columns(pl.col("historical_episode_count").fill_null(0))
        .with_columns(
            pl.coalesce(
                "own_median", "group_median", pl.lit(network_median, dtype=pl.Float64)
            ).alias("historical_median_duration"),
            pl.coalesce(
                "own_p90", "group_p90", pl.lit(network_p90, dtype=pl.Float64)
            ).alias("historical_p90_duration"),
            (pl.col("historical_episode_count") == 0).alias("historical_fallback"),
            pl.when(pl.col("own_median").is_not_null())
            .then(pl.lit("station"))
            .when(pl.col("group_median").is_not_null())
            .then(pl.lit("group"))
            .when(pl.lit(network_median is not None))
            .then(pl.lit("network"))
            .otherwise(pl.lit("unavailable"))
            .alias("historical_duration_source"),
            *[
                pl.when(pl.col("has_historical_profile"))
                .then(pl.col(c))
                .otherwise(None)
                .alias(c)
                for c in ["historical_activity_share", "historical_start_share"]
            ],
        )
        .drop("own_median", "own_p90", "group_median", "group_p90")
        .sort("station_id")
    )


def _nullable(name: str, values: np.ndarray, known: np.ndarray) -> pl.Series:
    return pl.Series(name, values).set(pl.Series(~known), None)


def make_prediction_samples(
    matrices: ActivityMatrices,
    profile: pl.DataFrame,
    origin: datetime,
    warmup_end: datetime,
    sample_start: datetime,
    sample_end: datetime,
    split: str,
    blackout_start: datetime,
    blackout_end: datetime,
) -> pl.DataFrame:
    """Объекты [sample_start, sample_end) с обрезанными по сплиту целями.

    Полная история непрерывна через сплиты. Эпизод определяется (station_id,
    start_bin), поэтому его ID не зависит от будущих эпизодов других станций.
    До первого активного окна мониторинг не ведётся. Скользящий знаменатель
    ограничен реально накопленной историей после первого наблюдения станции.

    Подтверждение первого активного окна ровно в sample_end допустимо: к этой
    границе окно уже целиком наблюдено. Прогнозы в sample_end не включаются.
    Будущий конец за границей сплита не сохраняется даже в служебных полях.
    """
    _validate(matrices)
    left = _index(sample_start, origin)
    boundary = _index(sample_end, origin)
    warm = _index(warmup_end, origin)
    n = matrices.activity.shape[1]
    if not 0 < warm <= left < boundary <= n:
        raise ValueError("Неверный порядок Warm-up и прогнозного периода")
    if set(profile["station_id"].to_list()) != set(matrices.station_ids.tolist()):
        raise ValueError("Профиль не соответствует справочнику")
    if profile["station_id"].n_unique() != profile.height:
        raise ValueError("Повторяющиеся станции профиля")
    if blackout_start >= blackout_end:
        raise ValueError("Неверное окно нарушения сбора")
    origin_np = np.datetime64(origin, "us")
    step = np.timedelta64(15, "m")
    pieces: list[pl.DataFrame] = []
    for row, station in enumerate(matrices.station_ids):
        activity = matrices.activity[row]
        edges = np.flatnonzero(np.diff(~activity, prepend=False, append=False))
        begins, stops = edges[::2], edges[1::2]
        keep = (begins > 0) & (begins < boundary) & (stops >= left)
        begins, stops = begins[keep], stops[keep]
        if not len(begins):
            continue
        max_bins = int((np.minimum(stops, boundary) - begins).max())
        schedule = np.r_[
            np.array(PREDICTION_AGES_MIN) // 15,
            np.arange(2 * DAILY_REPEAT_MIN // 15, max_bins + 1, DAILY_REPEAT_MIN // 15),
        ]
        positions = begins[:, None] + schedule
        candidates = (
            (positions <= stops[:, None]) & (positions >= left) & (positions < boundary)
        )
        ep_idx, age_idx = np.nonzero(candidates)
        if not len(ep_idx):
            continue
        begin, stop = begins[ep_idx], stops[ep_idx]
        prediction = positions[ep_idx, age_idx]
        elapsed = (prediction - begin) * 15
        clipped_stop = np.minimum(stop, boundary)
        regression_known = (stop < n) & (stop + 1 <= boundary)
        # Никакой полной матрицы накопительных сумм: только два вектора БС.
        prefix_act = np.r_[0, np.cumsum(activity, dtype=np.int32)]
        prefix_start = np.r_[0, np.cumsum(matrices.has_start[row], dtype=np.int32)]
        first_seen = int(np.flatnonzero(activity)[0])
        times = origin_np + prediction * step
        starts = origin_np + begin * step
        observed_ends = origin_np + clipped_stop * step
        data: dict[str, object] = {
            "station_id": np.full(len(prediction), station, dtype=np.int64),
            "start_bin": begin,
            "prediction_time": times,
            "silence_start": starts,
            "elapsed_min": elapsed,
            "observed_end": observed_ends,
            "observed_remaining_min": (clipped_stop - prediction) * 15,
            "regression_target_known": regression_known,
            "remaining_duration_min": _nullable(
                "remaining_duration_min", (stop - prediction) * 15, regression_known
            ),
            "target_available_time": _nullable(
                "target_available_time", origin_np + (stop + 1) * step, regression_known
            ),
            "prediction_in_blackout": (times >= np.datetime64(blackout_start))
            & (times < np.datetime64(blackout_end)),
            "observed_interval_overlaps_blackout": (
                starts < np.datetime64(blackout_end)
            )
            & (observed_ends > np.datetime64(blackout_start)),
            "target_interval_overlaps_blackout": (times < np.datetime64(blackout_end))
            & (observed_ends > np.datetime64(blackout_start)),
        }
        for horizon in (60, 120):
            positive = clipped_stop >= prediction + horizon // 15
            negative = regression_known & (stop < prediction + horizon // 15)
            known = positive | negative
            data[f"continues_{horizon}_min"] = _nullable(
                f"continues_{horizon}_min", positive, known
            )
            data[f"continues_{horizon}_known"] = known
        for label, bins in [("24h", 96), ("7d", 672)]:
            history_start = np.maximum(first_seen, prediction - bins)
            denominator = prediction - history_start
            data[f"history_bins_{label}"] = denominator
            data[f"activity_share_{label}"] = (
                prefix_act[prediction] - prefix_act[history_start]
            ) / denominator
            data[f"start_share_{label}"] = (
                prefix_start[prediction] - prefix_start[history_start]
            ) / denominator
        history_start_time = origin_np + np.maximum(first_seen, prediction - 672) * step
        data["history_7d_overlaps_blackout"] = (
            history_start_time < np.datetime64(blackout_end)
        ) & (times > np.datetime64(blackout_start))
        pieces.append(pl.DataFrame(data))
    # Явная схема сохраняет типы даже при отсутствии кандидатов.
    schema: dict[str, Any] = {
        "station_id": pl.Int64,
        "start_bin": pl.Int64,
        "prediction_time": pl.Datetime("us"),
        "silence_start": pl.Datetime("us"),
        "elapsed_min": pl.Int64,
        "observed_end": pl.Datetime("us"),
        "observed_remaining_min": pl.Int64,
        "regression_target_known": pl.Boolean,
        "remaining_duration_min": pl.Int64,
        "target_available_time": pl.Datetime("us"),
        "prediction_in_blackout": pl.Boolean,
        "observed_interval_overlaps_blackout": pl.Boolean,
        "target_interval_overlaps_blackout": pl.Boolean,
        "continues_60_min": pl.Boolean,
        "continues_60_known": pl.Boolean,
        "continues_120_min": pl.Boolean,
        "continues_120_known": pl.Boolean,
        "history_bins_24h": pl.Int64,
        "activity_share_24h": pl.Float64,
        "start_share_24h": pl.Float64,
        "history_bins_7d": pl.Int64,
        "activity_share_7d": pl.Float64,
        "start_share_7d": pl.Float64,
        "history_7d_overlaps_blackout": pl.Boolean,
    }
    frame = pl.concat(pieces) if pieces else pl.DataFrame(schema=schema)
    return (
        frame.with_columns(
            pl.concat_str(
                pl.col("station_id"), pl.col("start_bin"), separator=":"
            ).alias("episode_id"),
            pl.lit(split).alias("split"),
            pl.col("prediction_time").dt.hour().alias("prediction_hour"),
            (pl.col("prediction_time").dt.weekday() - 1).alias("prediction_dayofweek"),
            pl.col("silence_start").dt.hour().alias("start_hour"),
            (pl.col("silence_start").dt.weekday() - 1).alias("start_dayofweek"),
        )
        .with_columns(
            ((pl.col("prediction_hour") >= 22) | (pl.col("prediction_hour") < 6)).alias(
                "prediction_is_night"
            ),
            (pl.col("prediction_dayofweek") >= 5).alias("prediction_is_weekend"),
        )
        .drop("start_bin")
        .join(profile, on="station_id", how="left", maintain_order="left")
        .select(*FEATURE_COLUMNS, *TARGET_COLUMNS, *SERVICE_COLUMNS)
    )
