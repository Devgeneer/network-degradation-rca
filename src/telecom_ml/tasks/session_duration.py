"""Каузальные признаки и оценка прогноза длительности сессий (`duration_sec`)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

import numpy as np
import polars as pl
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.preprocessing import StandardScaler

from telecom_ml.config import SplitsConfig
from telecom_ml.tasks.user_features import (
    BEHAVIOR_COLUMNS,
    LOG_COLUMNS,
    apply_empirical_bayes_smoothing,
    effective_station_coordinates,
    extract_user_features,
    fit_empirical_bayes_priors,
)

TimeUnit = Literal["ns", "us", "ms"]

STANDALONE_FEATURE_COLUMNS: tuple[str, ...] = (
    "sec_to_07h_rollover",
    "sec_to_23h_rollover",
    "sec_to_tariff_rollover",
    "hour",
    "minute",
    "min_of_day",
    "weekday",
    "is_weekend",
    "tod_bucket",
    "sin_tod",
    "cos_tod",
    "is_unknown_station",
    "eff_lat",
    "eff_lon",
    "u_mean_dur_all",
    "u_mean_log_all",
    "u_zero_rate_all",
    "u_cap_rate_all",
    "u_ge1h_rate_all",
    "u_last_dur",
    "u_last_log_dur",
    "u_sec_since_last_end",
    "u_n_24h",
    "u_mean_dur_24h",
    "u_mean_log_24h",
    "u_n_7d",
    "u_mean_dur_7d",
    "u_mean_log_7d",
    "u_n_30d",
    "u_mean_dur_30d",
    "u_mean_log_30d",
    "u_zero_rate_30d",
    "u_cap_rate_30d",
    "u_ge1h_rate_30d",
    "u_active_open",
    "u_sec_since_prev_start",
    "u_starts_1h",
    "u_starts_24h",
    "u_same_station_as_prev",
    "ut_n_30d",
    "ut_mean_dur_30d",
    "ut_mean_log_30d",
    "ut_mean_log_all",
    "us_n_30d",
    "us_mean_dur_30d",
    "us_mean_log_30d",
    "us_mean_dur_all",
    "us_mean_log_all",
    "us_last_dur",
    "s_n_30d",
    "s_mean_dur_30d",
    "s_mean_log_30d",
    "s_zero_rate_30d",
    "s_cap_rate_30d",
    "s_n_7d",
    "s_mean_dur_7d",
    "s_mean_log_7d",
    "s_active_open",
    "s_starts_1h",
    "st_n_30d",
    "st_mean_log_30d",
)


def cluster_feature_columns(n_clusters: int = 5) -> tuple[str, ...]:
    """Возвращает имена признаков лаговых кластеров для заданного числа кластеров."""
    return (
        "prior_cluster_id",
        "prior_cl_high_conf",
        "prior_activity_tier",
        *(f"prior_cl_dist_{c}" for c in range(n_clusters)),
        "cl_online_min_day",
        "cl_med_ep_sec",
        "cl_ho_rate",
        "cl_night_sh",
        "cl_work_sh",
    )


CLUSTER_FEATURE_COLUMNS: tuple[str, ...] = cluster_feature_columns(5)

ALL_FEATURE_COLUMNS: tuple[str, ...] = (
    STANDALONE_FEATURE_COLUMNS + CLUSTER_FEATURE_COLUMNS
)

TIME_OF_DAY_LABELS: dict[int, str] = {
    0: "00–05 ночь",
    1: "06–11 утро",
    2: "12–17 день",
    3: "18–23 вечер",
}


def _one_tick(unit: TimeUnit) -> pl.Expr:
    if unit == "ns":
        return pl.duration(nanoseconds=1)
    if unit == "ms":
        return pl.duration(milliseconds=1)
    return pl.duration(microseconds=1)


def _ensure_required_columns(df: pl.DataFrame) -> pl.DataFrame:
    cols = set(df.columns)
    exprs: list[pl.Expr] = []
    if "duration_sec" not in cols:
        exprs.append(
            (pl.col("end_time") - pl.col("start_time"))
            .dt.total_seconds()
            .clip(lower_bound=0)
            .cast(pl.Int64)
            .alias("duration_sec")
        )
    if "is_collection_blackout" not in cols:
        exprs.append(pl.lit(False).alias("is_collection_blackout"))
    if "is_right_censored_window" not in cols:
        exprs.append(pl.lit(False).alias("is_right_censored_window"))
    if exprs:
        df = df.with_columns(exprs)
        cols = set(df.columns)

    extra: list[pl.Expr] = []
    if "is_capped_3h" not in cols:
        extra.append(
            pl.col("duration_sec").is_between(10795, 10805).alias("is_capped_3h")
        )
    if "is_over_3h" not in cols:
        extra.append((pl.col("duration_sec") > 10805).alias("is_over_3h"))
    if "sec_to_07h_rollover" not in cols or "sec_to_23h_rollover" not in cols:
        sod = (
            pl.col("start_time").dt.hour().cast(pl.Int32) * 3600
            + pl.col("start_time").dt.minute().cast(pl.Int32) * 60
            + pl.col("start_time").dt.second().cast(pl.Int32)
        )
        if "sec_to_07h_rollover" not in cols:
            extra.append(((25200 - sod + 86400) % 86400).alias("sec_to_07h_rollover"))
        if "sec_to_23h_rollover" not in cols:
            extra.append(((82800 - sod + 86400) % 86400).alias("sec_to_23h_rollover"))
    if extra:
        df = df.with_columns(extra)
    if "sec_to_tariff_rollover" not in df.columns:
        df = df.with_columns(
            pl.min_horizontal("sec_to_07h_rollover", "sec_to_23h_rollover").alias(
                "sec_to_tariff_rollover"
            )
        )
    return df


def build_causal_session_features(
    sessions: pl.DataFrame | pl.LazyFrame,
    stations: pl.DataFrame | pl.LazyFrame,
    *,
    exclude_history_blackout: bool = True,
) -> pl.DataFrame:
    """Строит строго каузальные as-of признаки на момент старта `start_time`.

    Инварианты каузальности для каждой сессии `i` с началом `t_i`:
    - В завершённую историю (`u_*`, `ut_*`, `us_*`, `s_*`, `st_*`) попадают только
      сессии `j`, удовлетворяющие `(start_j < t_i) & (end_j <= t_i)` — через
      `avail_time = max(end_time, start_time + 1 tick)`.
    - В счётчики стартов и активных открытых сессий (`*_active_open`, `*_starts_*`)
      входят только строго более ранние старты (`start_j < t_i`), поэтому
      одновременные старты (`start_j == t_i`) получают одинаковый контекст и не
      зависят от порядка строк или будущего `end_time`.
    - Неизвестная станция (`station_id == -1`) не агрегируется в станционную историю
      (`s_*`, `st_*`, `us_*` остаются `null`).
    """
    raw = sessions.collect() if isinstance(sessions, pl.LazyFrame) else sessions
    df_in = _ensure_required_columns(raw)
    st_coords = effective_station_coordinates(stations).collect()

    time_dtype = df_in.schema["start_time"]
    unit: TimeUnit = (
        time_dtype.time_unit
        if isinstance(time_dtype, pl.Datetime)
        and time_dtype.time_unit in ("ns", "us", "ms")
        else "us"
    )
    tick = _one_tick(unit)

    base = df_in.with_row_index("_row_id").with_columns(
        pl.when(pl.col("end_time") > pl.col("start_time"))
        .then(pl.col("end_time"))
        .otherwise(pl.col("start_time") + tick)
        .alias("avail_time"),
        pl.col("duration_sec").cast(pl.Float64).log1p().alias("log_dur"),
        (pl.col("duration_sec") == 0).cast(pl.Int32).alias("is_zero"),
        pl.col("is_capped_3h").cast(pl.Int32).alias("is_cap3h_i"),
        (pl.col("duration_sec") >= 3600).cast(pl.Int32).alias("is_ge1h"),
        pl.col("start_time").dt.month().cast(pl.Int32).alias("target_month"),
        pl.col("start_time").dt.hour().cast(pl.Int8).alias("hour"),
        pl.col("start_time").dt.minute().cast(pl.Int8).alias("minute"),
        (
            pl.col("start_time").dt.hour().cast(pl.Int16) * 60
            + pl.col("start_time").dt.minute().cast(pl.Int16)
        ).alias("min_of_day"),
        pl.col("start_time").dt.weekday().cast(pl.Int8).alias("weekday"),
        (pl.col("start_time").dt.weekday() >= 6).cast(pl.Int8).alias("is_weekend"),
        (pl.col("start_time").dt.hour() // 6).cast(pl.Int8).alias("tod_bucket"),
        (pl.col("start_time") - tick).alias("strict_before_t"),
        (pl.col("start_time") - pl.duration(hours=1)).alias("t_m1h"),
        (pl.col("start_time") - pl.duration(hours=24)).alias("t_m24h"),
        (pl.col("start_time") - pl.duration(days=7)).alias("t_m7d"),
        (pl.col("start_time") - pl.duration(days=30)).alias("t_m30d"),
    )

    hist_src = (
        base.filter(~pl.col("is_collection_blackout"))
        if exclude_history_blackout
        else base
    )

    # 1. Завершённая и стартовая история пользователя
    u_avail = (
        hist_src.group_by("user_id", "avail_time")
        .agg(
            pl.len().cast(pl.Int64).alias("c_n"),
            pl.col("duration_sec").sum().cast(pl.Float64).alias("c_dur"),
            pl.col("log_dur").sum().alias("c_log"),
            pl.col("is_zero").sum().cast(pl.Int64).alias("c_zero"),
            pl.col("is_cap3h_i").sum().cast(pl.Int64).alias("c_cap"),
            pl.col("is_ge1h").sum().cast(pl.Int64).alias("c_ge1h"),
            pl.col("duration_sec").mean().cast(pl.Float64).alias("u_last_dur"),
            pl.col("log_dur").mean().alias("u_last_log_dur"),
        )
        .sort("user_id", "avail_time")
        .with_columns(
            pl.col("c_n").cum_sum().over("user_id").alias("u_n"),
            pl.col("c_dur").cum_sum().over("user_id").alias("u_dur"),
            pl.col("c_log").cum_sum().over("user_id").alias("u_log"),
            pl.col("c_zero").cum_sum().over("user_id").alias("u_zero"),
            pl.col("c_cap").cum_sum().over("user_id").alias("u_cap"),
            pl.col("c_ge1h").cum_sum().over("user_id").alias("u_ge1h"),
        )
        .select(
            "user_id",
            "avail_time",
            "u_n",
            "u_dur",
            "u_log",
            "u_zero",
            "u_cap",
            "u_ge1h",
            "u_last_dur",
            "u_last_log_dur",
        )
    )
    u_starts = (
        hist_src.group_by("user_id", "start_time")
        .agg(
            pl.len().cast(pl.Int64).alias("s_n"),
            pl.when(pl.col("station_id").n_unique() == 1)
            .then(pl.col("station_id").first())
            .otherwise(pl.lit(-1, dtype=pl.Int32))
            .alias("prev_st"),
        )
        .sort("user_id", "start_time")
        .with_columns(pl.col("s_n").cum_sum().over("user_id").alias("u_starts"))
        .select("user_id", pl.col("start_time").alias("s_time"), "u_starts", "prev_st")
    )

    u_q = base.select(
        "_row_id",
        "user_id",
        "station_id",
        "start_time",
        "strict_before_t",
        "t_m1h",
        "t_m24h",
        "t_m7d",
        "t_m30d",
    ).sort("user_id", "start_time")
    uj0 = u_q.join_asof(
        u_avail,
        left_on="start_time",
        right_on="avail_time",
        by="user_id",
        strategy="backward",
        check_sortedness=False,
    )
    uj24 = u_q.select("_row_id", "user_id", "t_m24h").join_asof(
        u_avail.select(
            "user_id",
            "avail_time",
            pl.col("u_n").alias("u24_n"),
            pl.col("u_dur").alias("u24_dur"),
            pl.col("u_log").alias("u24_log"),
        ),
        left_on="t_m24h",
        right_on="avail_time",
        by="user_id",
        strategy="backward",
        check_sortedness=False,
    )
    uj7 = u_q.select("_row_id", "user_id", "t_m7d").join_asof(
        u_avail.select(
            "user_id",
            "avail_time",
            pl.col("u_n").alias("u7_n"),
            pl.col("u_dur").alias("u7_dur"),
            pl.col("u_log").alias("u7_log"),
        ),
        left_on="t_m7d",
        right_on="avail_time",
        by="user_id",
        strategy="backward",
        check_sortedness=False,
    )
    uj30 = u_q.select("_row_id", "user_id", "t_m30d").join_asof(
        u_avail.select(
            "user_id",
            "avail_time",
            pl.col("u_n").alias("u30_n"),
            pl.col("u_dur").alias("u30_dur"),
            pl.col("u_log").alias("u30_log"),
            pl.col("u_zero").alias("u30_zero"),
            pl.col("u_cap").alias("u30_cap"),
            pl.col("u_ge1h").alias("u30_ge1h"),
        ),
        left_on="t_m30d",
        right_on="avail_time",
        by="user_id",
        strategy="backward",
        check_sortedness=False,
    )
    ujs = u_q.select("_row_id", "user_id", "strict_before_t").join_asof(
        u_starts,
        left_on="strict_before_t",
        right_on="s_time",
        by="user_id",
        strategy="backward",
        check_sortedness=False,
    )
    ujs1h = u_q.select("_row_id", "user_id", "t_m1h").join_asof(
        u_starts.select("user_id", "s_time", pl.col("u_starts").alias("u1h_starts")),
        left_on="t_m1h",
        right_on="s_time",
        by="user_id",
        strategy="backward",
        check_sortedness=False,
    )
    ujs24h = u_q.select("_row_id", "user_id", "t_m24h").join_asof(
        u_starts.select("user_id", "s_time", pl.col("u_starts").alias("u24h_starts")),
        left_on="t_m24h",
        right_on="s_time",
        by="user_id",
        strategy="backward",
        check_sortedness=False,
    )

    u_feats = (
        pl.DataFrame(
            {
                "_row_id": u_q["_row_id"],
                "u_n_completed": uj0["u_n"].fill_null(0).cast(pl.Int64),
                "u_mean_dur_all": uj0["u_dur"] / uj0["u_n"],
                "u_mean_log_all": uj0["u_log"] / uj0["u_n"],
                "u_zero_rate_all": uj0["u_zero"] / uj0["u_n"],
                "u_cap_rate_all": uj0["u_cap"] / uj0["u_n"],
                "u_ge1h_rate_all": uj0["u_ge1h"] / uj0["u_n"],
                "u_last_dur": uj0["u_last_dur"],
                "u_last_log_dur": uj0["u_last_log_dur"],
                "u_sec_since_last_end": (u_q["start_time"] - uj0["avail_time"])
                .dt.total_seconds()
                .clip(lower_bound=0)
                .cast(pl.Float64),
                "u_n_24h": (uj0["u_n"].fill_null(0) - uj24["u24_n"].fill_null(0)).cast(
                    pl.Int64
                ),
                "u_dur_24h": uj0["u_dur"].fill_null(0.0)
                - uj24["u24_dur"].fill_null(0.0),
                "u_log_24h": uj0["u_log"].fill_null(0.0)
                - uj24["u24_log"].fill_null(0.0),
                "u_n_7d": (uj0["u_n"].fill_null(0) - uj7["u7_n"].fill_null(0)).cast(
                    pl.Int64
                ),
                "u_dur_7d": uj0["u_dur"].fill_null(0.0) - uj7["u7_dur"].fill_null(0.0),
                "u_log_7d": uj0["u_log"].fill_null(0.0) - uj7["u7_log"].fill_null(0.0),
                "u_n_30d": (uj0["u_n"].fill_null(0) - uj30["u30_n"].fill_null(0)).cast(
                    pl.Int64
                ),
                "u_dur_30d": uj0["u_dur"].fill_null(0.0)
                - uj30["u30_dur"].fill_null(0.0),
                "u_log_30d": uj0["u_log"].fill_null(0.0)
                - uj30["u30_log"].fill_null(0.0),
                "u_zero_30d": uj0["u_zero"].fill_null(0)
                - uj30["u30_zero"].fill_null(0),
                "u_cap_30d": uj0["u_cap"].fill_null(0) - uj30["u30_cap"].fill_null(0),
                "u_ge1h_30d": uj0["u_ge1h"].fill_null(0)
                - uj30["u30_ge1h"].fill_null(0),
                "u_active_open": (
                    ujs["u_starts"].fill_null(0) - uj0["u_n"].fill_null(0)
                )
                .clip(lower_bound=0)
                .cast(pl.Int64),
                "u_sec_since_prev_start": (u_q["start_time"] - ujs["s_time"])
                .dt.total_seconds()
                .clip(lower_bound=0)
                .cast(pl.Float64),
                "u_starts_1h": (
                    ujs["u_starts"].fill_null(0) - ujs1h["u1h_starts"].fill_null(0)
                )
                .clip(lower_bound=0)
                .cast(pl.Int64),
                "u_starts_24h": (
                    ujs["u_starts"].fill_null(0) - ujs24h["u24h_starts"].fill_null(0)
                )
                .clip(lower_bound=0)
                .cast(pl.Int64),
                "u_same_station_as_prev": (
                    (u_q["station_id"] >= 0) & (u_q["station_id"] == ujs["prev_st"])
                )
                .fill_null(False)
                .cast(pl.Int8),
            }
        )
        .with_columns(
            pl.when(pl.col("u_n_24h") > 0)
            .then(pl.col("u_dur_24h") / pl.col("u_n_24h"))
            .otherwise(None)
            .alias("u_mean_dur_24h"),
            pl.when(pl.col("u_n_24h") > 0)
            .then(pl.col("u_log_24h") / pl.col("u_n_24h"))
            .otherwise(None)
            .alias("u_mean_log_24h"),
            pl.when(pl.col("u_n_7d") > 0)
            .then(pl.col("u_dur_7d") / pl.col("u_n_7d"))
            .otherwise(None)
            .alias("u_mean_dur_7d"),
            pl.when(pl.col("u_n_7d") > 0)
            .then(pl.col("u_log_7d") / pl.col("u_n_7d"))
            .otherwise(None)
            .alias("u_mean_log_7d"),
            pl.when(pl.col("u_n_30d") > 0)
            .then(pl.col("u_dur_30d") / pl.col("u_n_30d"))
            .otherwise(None)
            .alias("u_mean_dur_30d"),
            pl.when(pl.col("u_n_30d") > 0)
            .then(pl.col("u_log_30d") / pl.col("u_n_30d"))
            .otherwise(None)
            .alias("u_mean_log_30d"),
            pl.when(pl.col("u_n_30d") > 0)
            .then(pl.col("u_zero_30d") / pl.col("u_n_30d"))
            .otherwise(None)
            .alias("u_zero_rate_30d"),
            pl.when(pl.col("u_n_30d") > 0)
            .then(pl.col("u_cap_30d") / pl.col("u_n_30d"))
            .otherwise(None)
            .alias("u_cap_rate_30d"),
            pl.when(pl.col("u_n_30d") > 0)
            .then(pl.col("u_ge1h_30d") / pl.col("u_n_30d"))
            .otherwise(None)
            .alias("u_ge1h_rate_30d"),
        )
        .drop(
            "u_dur_24h",
            "u_log_24h",
            "u_dur_7d",
            "u_log_7d",
            "u_dur_30d",
            "u_log_30d",
            "u_zero_30d",
            "u_cap_30d",
            "u_ge1h_30d",
        )
    )

    # 2. Завершённая история пользователь × время суток (6-часовой интервал)
    ut_avail = (
        hist_src.group_by("user_id", "tod_bucket", "avail_time")
        .agg(
            pl.len().cast(pl.Int64).alias("c_n"),
            pl.col("duration_sec").sum().cast(pl.Float64).alias("c_dur"),
            pl.col("log_dur").sum().alias("c_log"),
        )
        .sort("user_id", "tod_bucket", "avail_time")
        .with_columns(
            pl.col("c_n").cum_sum().over("user_id", "tod_bucket").alias("ut_n"),
            pl.col("c_dur").cum_sum().over("user_id", "tod_bucket").alias("ut_dur"),
            pl.col("c_log").cum_sum().over("user_id", "tod_bucket").alias("ut_log"),
        )
        .select("user_id", "tod_bucket", "avail_time", "ut_n", "ut_dur", "ut_log")
    )
    ut_q = base.select("_row_id", "user_id", "tod_bucket", "start_time", "t_m30d").sort(
        "user_id", "tod_bucket", "start_time"
    )
    utj0 = ut_q.join_asof(
        ut_avail,
        left_on="start_time",
        right_on="avail_time",
        by=["user_id", "tod_bucket"],
        strategy="backward",
        check_sortedness=False,
    )
    utj30 = ut_q.select("_row_id", "user_id", "tod_bucket", "t_m30d").join_asof(
        ut_avail.select(
            "user_id",
            "tod_bucket",
            "avail_time",
            pl.col("ut_n").alias("ut30_n"),
            pl.col("ut_dur").alias("ut30_dur"),
            pl.col("ut_log").alias("ut30_log"),
        ),
        left_on="t_m30d",
        right_on="avail_time",
        by=["user_id", "tod_bucket"],
        strategy="backward",
        check_sortedness=False,
    )
    ut_feats = (
        pl.DataFrame(
            {
                "_row_id": ut_q["_row_id"],
                "ut_n_30d": (
                    utj0["ut_n"].fill_null(0) - utj30["ut30_n"].fill_null(0)
                ).cast(pl.Int64),
                "ut_dur_30d": utj0["ut_dur"].fill_null(0.0)
                - utj30["ut30_dur"].fill_null(0.0),
                "ut_log_30d": utj0["ut_log"].fill_null(0.0)
                - utj30["ut30_log"].fill_null(0.0),
                "ut_mean_log_all": utj0["ut_log"] / utj0["ut_n"],
            }
        )
        .with_columns(
            pl.when(pl.col("ut_n_30d") > 0)
            .then(pl.col("ut_dur_30d") / pl.col("ut_n_30d"))
            .otherwise(None)
            .alias("ut_mean_dur_30d"),
            pl.when(pl.col("ut_n_30d") > 0)
            .then(pl.col("ut_log_30d") / pl.col("ut_n_30d"))
            .otherwise(None)
            .alias("ut_mean_log_30d"),
        )
        .drop("ut_dur_30d", "ut_log_30d")
    )

    # 3. Завершённая история пользователь × базовая станция (только station_id >= 0)
    known_hist = hist_src.filter(pl.col("station_id") >= 0)
    known_base = base.filter(pl.col("station_id") >= 0)

    us_avail = (
        known_hist.group_by("user_id", "station_id", "avail_time")
        .agg(
            pl.len().cast(pl.Int64).alias("c_n"),
            pl.col("duration_sec").sum().cast(pl.Float64).alias("c_dur"),
            pl.col("log_dur").sum().alias("c_log"),
            pl.col("duration_sec").mean().cast(pl.Float64).alias("us_last_dur"),
        )
        .sort("user_id", "station_id", "avail_time")
        .with_columns(
            pl.col("c_n").cum_sum().over("user_id", "station_id").alias("us_n"),
            pl.col("c_dur").cum_sum().over("user_id", "station_id").alias("us_dur"),
            pl.col("c_log").cum_sum().over("user_id", "station_id").alias("us_log"),
        )
        .select(
            "user_id",
            "station_id",
            "avail_time",
            "us_n",
            "us_dur",
            "us_log",
            "us_last_dur",
        )
    )
    us_q = known_base.select(
        "_row_id", "user_id", "station_id", "start_time", "t_m30d"
    ).sort("user_id", "station_id", "start_time")
    usj0 = us_q.join_asof(
        us_avail,
        left_on="start_time",
        right_on="avail_time",
        by=["user_id", "station_id"],
        strategy="backward",
        check_sortedness=False,
    )
    usj30 = us_q.select("_row_id", "user_id", "station_id", "t_m30d").join_asof(
        us_avail.select(
            "user_id",
            "station_id",
            "avail_time",
            pl.col("us_n").alias("us30_n"),
            pl.col("us_dur").alias("us30_dur"),
            pl.col("us_log").alias("us30_log"),
        ),
        left_on="t_m30d",
        right_on="avail_time",
        by=["user_id", "station_id"],
        strategy="backward",
        check_sortedness=False,
    )
    us_feats = (
        pl.DataFrame(
            {
                "_row_id": us_q["_row_id"],
                "us_n_30d": (
                    usj0["us_n"].fill_null(0) - usj30["us30_n"].fill_null(0)
                ).cast(pl.Int64),
                "us_dur_30d": usj0["us_dur"].fill_null(0.0)
                - usj30["us30_dur"].fill_null(0.0),
                "us_log_30d": usj0["us_log"].fill_null(0.0)
                - usj30["us30_log"].fill_null(0.0),
                "us_mean_dur_all": usj0["us_dur"] / usj0["us_n"],
                "us_mean_log_all": usj0["us_log"] / usj0["us_n"],
                "us_last_dur": usj0["us_last_dur"],
            }
        )
        .with_columns(
            pl.when(pl.col("us_n_30d") > 0)
            .then(pl.col("us_dur_30d") / pl.col("us_n_30d"))
            .otherwise(None)
            .alias("us_mean_dur_30d"),
            pl.when(pl.col("us_n_30d") > 0)
            .then(pl.col("us_log_30d") / pl.col("us_n_30d"))
            .otherwise(None)
            .alias("us_mean_log_30d"),
        )
        .drop("us_dur_30d", "us_log_30d")
    )

    # 4. Завершённая и стартовая история базовой станции (только station_id >= 0)
    s_avail = (
        known_hist.group_by("station_id", "avail_time")
        .agg(
            pl.len().cast(pl.Int64).alias("c_n"),
            pl.col("duration_sec").sum().cast(pl.Float64).alias("c_dur"),
            pl.col("log_dur").sum().alias("c_log"),
            pl.col("is_zero").sum().cast(pl.Int64).alias("c_zero"),
            pl.col("is_cap3h_i").sum().cast(pl.Int64).alias("c_cap"),
        )
        .sort("station_id", "avail_time")
        .with_columns(
            pl.col("c_n").cum_sum().over("station_id").alias("s_n"),
            pl.col("c_dur").cum_sum().over("station_id").alias("s_dur"),
            pl.col("c_log").cum_sum().over("station_id").alias("s_log"),
            pl.col("c_zero").cum_sum().over("station_id").alias("s_zero"),
            pl.col("c_cap").cum_sum().over("station_id").alias("s_cap"),
        )
        .select("station_id", "avail_time", "s_n", "s_dur", "s_log", "s_zero", "s_cap")
    )
    s_starts = (
        known_hist.group_by("station_id", "start_time")
        .agg(pl.len().cast(pl.Int64).alias("ss_n"))
        .sort("station_id", "start_time")
        .with_columns(pl.col("ss_n").cum_sum().over("station_id").alias("s_starts"))
        .select("station_id", pl.col("start_time").alias("s_time"), "s_starts")
    )
    s_q = known_base.select(
        "_row_id",
        "station_id",
        "start_time",
        "strict_before_t",
        "t_m7d",
        "t_m30d",
        "t_m1h",
    ).sort("station_id", "start_time")
    sj0 = s_q.join_asof(
        s_avail,
        left_on="start_time",
        right_on="avail_time",
        by="station_id",
        strategy="backward",
        check_sortedness=False,
    )
    sj7 = s_q.select("_row_id", "station_id", "t_m7d").join_asof(
        s_avail.select(
            "station_id",
            "avail_time",
            pl.col("s_n").alias("s7_n"),
            pl.col("s_dur").alias("s7_dur"),
            pl.col("s_log").alias("s7_log"),
        ),
        left_on="t_m7d",
        right_on="avail_time",
        by="station_id",
        strategy="backward",
        check_sortedness=False,
    )
    sj30 = s_q.select("_row_id", "station_id", "t_m30d").join_asof(
        s_avail.select(
            "station_id",
            "avail_time",
            pl.col("s_n").alias("s30_n"),
            pl.col("s_dur").alias("s30_dur"),
            pl.col("s_log").alias("s30_log"),
            pl.col("s_zero").alias("s30_zero"),
            pl.col("s_cap").alias("s30_cap"),
        ),
        left_on="t_m30d",
        right_on="avail_time",
        by="station_id",
        strategy="backward",
        check_sortedness=False,
    )
    sjs = s_q.select("_row_id", "station_id", "strict_before_t").join_asof(
        s_starts,
        left_on="strict_before_t",
        right_on="s_time",
        by="station_id",
        strategy="backward",
        check_sortedness=False,
    )
    sjs1h = s_q.select("_row_id", "station_id", "t_m1h").join_asof(
        s_starts.select("station_id", "s_time", pl.col("s_starts").alias("s1h_starts")),
        left_on="t_m1h",
        right_on="s_time",
        by="station_id",
        strategy="backward",
        check_sortedness=False,
    )
    s_feats = (
        pl.DataFrame(
            {
                "_row_id": s_q["_row_id"],
                "s_n_30d": (sj0["s_n"].fill_null(0) - sj30["s30_n"].fill_null(0)).cast(
                    pl.Int64
                ),
                "s_dur_30d": sj0["s_dur"].fill_null(0.0)
                - sj30["s30_dur"].fill_null(0.0),
                "s_log_30d": sj0["s_log"].fill_null(0.0)
                - sj30["s30_log"].fill_null(0.0),
                "s_zero_30d": sj0["s_zero"].fill_null(0)
                - sj30["s30_zero"].fill_null(0),
                "s_cap_30d": sj0["s_cap"].fill_null(0) - sj30["s30_cap"].fill_null(0),
                "s_n_7d": (sj0["s_n"].fill_null(0) - sj7["s7_n"].fill_null(0)).cast(
                    pl.Int64
                ),
                "s_dur_7d": sj0["s_dur"].fill_null(0.0) - sj7["s7_dur"].fill_null(0.0),
                "s_log_7d": sj0["s_log"].fill_null(0.0) - sj7["s7_log"].fill_null(0.0),
                "s_active_open": (
                    sjs["s_starts"].fill_null(0) - sj0["s_n"].fill_null(0)
                )
                .clip(lower_bound=0)
                .cast(pl.Int64),
                "s_starts_1h": (
                    sjs["s_starts"].fill_null(0) - sjs1h["s1h_starts"].fill_null(0)
                )
                .clip(lower_bound=0)
                .cast(pl.Int64),
            }
        )
        .with_columns(
            pl.when(pl.col("s_n_30d") > 0)
            .then(pl.col("s_dur_30d") / pl.col("s_n_30d"))
            .otherwise(None)
            .alias("s_mean_dur_30d"),
            pl.when(pl.col("s_n_30d") > 0)
            .then(pl.col("s_log_30d") / pl.col("s_n_30d"))
            .otherwise(None)
            .alias("s_mean_log_30d"),
            pl.when(pl.col("s_n_30d") > 0)
            .then(pl.col("s_zero_30d") / pl.col("s_n_30d"))
            .otherwise(None)
            .alias("s_zero_rate_30d"),
            pl.when(pl.col("s_n_30d") > 0)
            .then(pl.col("s_cap_30d") / pl.col("s_n_30d"))
            .otherwise(None)
            .alias("s_cap_rate_30d"),
            pl.when(pl.col("s_n_7d") > 0)
            .then(pl.col("s_dur_7d") / pl.col("s_n_7d"))
            .otherwise(None)
            .alias("s_mean_dur_7d"),
            pl.when(pl.col("s_n_7d") > 0)
            .then(pl.col("s_log_7d") / pl.col("s_n_7d"))
            .otherwise(None)
            .alias("s_mean_log_7d"),
        )
        .drop(
            "s_dur_30d",
            "s_log_30d",
            "s_zero_30d",
            "s_cap_30d",
            "s_dur_7d",
            "s_log_7d",
        )
    )

    # 5. Завершённая история базовая станция × время суток (только station_id >= 0)
    st_avail = (
        known_hist.group_by("station_id", "tod_bucket", "avail_time")
        .agg(
            pl.len().cast(pl.Int64).alias("c_n"),
            pl.col("log_dur").sum().alias("c_log"),
        )
        .sort("station_id", "tod_bucket", "avail_time")
        .with_columns(
            pl.col("c_n").cum_sum().over("station_id", "tod_bucket").alias("st_n"),
            pl.col("c_log").cum_sum().over("station_id", "tod_bucket").alias("st_log"),
        )
        .select("station_id", "tod_bucket", "avail_time", "st_n", "st_log")
    )
    st_q = known_base.select(
        "_row_id", "station_id", "tod_bucket", "start_time", "t_m30d"
    ).sort("station_id", "tod_bucket", "start_time")
    stj0 = st_q.join_asof(
        st_avail,
        left_on="start_time",
        right_on="avail_time",
        by=["station_id", "tod_bucket"],
        strategy="backward",
        check_sortedness=False,
    )
    stj30 = st_q.select("_row_id", "station_id", "tod_bucket", "t_m30d").join_asof(
        st_avail.select(
            "station_id",
            "tod_bucket",
            "avail_time",
            pl.col("st_n").alias("st30_n"),
            pl.col("st_log").alias("st30_log"),
        ),
        left_on="t_m30d",
        right_on="avail_time",
        by=["station_id", "tod_bucket"],
        strategy="backward",
        check_sortedness=False,
    )
    st_feats = (
        pl.DataFrame(
            {
                "_row_id": st_q["_row_id"],
                "st_n_30d": (
                    stj0["st_n"].fill_null(0) - stj30["st30_n"].fill_null(0)
                ).cast(pl.Int64),
                "st_log_30d": stj0["st_log"].fill_null(0.0)
                - stj30["st30_log"].fill_null(0.0),
            }
        )
        .with_columns(
            pl.when(pl.col("st_n_30d") > 0)
            .then(pl.col("st_log_30d") / pl.col("st_n_30d"))
            .otherwise(None)
            .alias("st_mean_log_30d")
        )
        .drop("st_log_30d")
    )

    return (
        base.select(
            "_row_id",
            "user_id",
            "station_id",
            "start_time",
            "end_time",
            "duration_sec",
            "is_collection_blackout",
            "is_right_censored_window",
            "is_capped_3h",
            "is_over_3h",
            "sec_to_07h_rollover",
            "sec_to_23h_rollover",
            "sec_to_tariff_rollover",
            "target_month",
            "hour",
            "minute",
            "min_of_day",
            "weekday",
            "is_weekend",
            "tod_bucket",
            (pl.col("station_id") == -1).cast(pl.Int8).alias("is_unknown_station"),
            (2.0 * np.pi * pl.col("min_of_day").cast(pl.Float64) / 1440.0)
            .sin()
            .alias("sin_tod"),
            (2.0 * np.pi * pl.col("min_of_day").cast(pl.Float64) / 1440.0)
            .cos()
            .alias("cos_tod"),
        )
        .join(st_coords, on="station_id", how="left")
        .join(u_feats, on="_row_id", how="left")
        .join(ut_feats, on="_row_id", how="left")
        .join(us_feats, on="_row_id", how="left")
        .join(s_feats, on="_row_id", how="left")
        .join(st_feats, on="_row_id", how="left")
        .sort("_row_id")
        .drop("_row_id")
    )


def _name_behavioral_clusters(prof_df: pl.DataFrame) -> dict[int, str]:
    rem = {int(r["cluster_id"]): r for r in prof_df.to_dicts()}
    seg_names: dict[int, str] = {}
    rules = [
        (
            lambda r: float(r["handovers_per_online_hour"] or 0.0),
            "Интенсивные переключения сот (3GPP High-Mobility)",
        ),
        (
            lambda r: float(r["work_offwork_km"] or 0.0),
            "Городские маятниковые комьютеры (Home–Work)",
        ),
        (
            lambda r: float(r["night_online_share"] or 0.0),
            "Длительные и ночные соединения",
        ),
        (
            lambda r: float(r["workday_online_share"] or 0.0),
            "Локальные дневные будничные",
        ),
        (
            lambda r: float(r["evening_online_share"] or 0.0),
            "Локальные вечерние резиденты",
        ),
    ]
    for score_fn, label in rules:
        if not rem:
            break
        best = max(rem, key=lambda cid: score_fn(rem[cid]))
        seg_names[best] = label
        rem.pop(best)
    for cid in sorted(rem):
        seg_names[cid] = f"Поведенческий класс {cid}"
    return seg_names


def build_causal_lagged_user_clusters(
    sessions: pl.DataFrame | pl.LazyFrame,
    stations: pl.DataFrame | pl.LazyFrame,
    splits: SplitsConfig,
    *,
    n_clusters: int = 5,
    min_geo_events: int = 5,
    pca_variance: float = 0.90,
    winsor_quantiles: tuple[float, float] = (0.005, 0.995),
    seed: int = 42,
) -> tuple[pl.DataFrame, dict[int, str]]:
    """Строит строго каузальные лаговые кластеры пользователей по завершённым месяцам.

    Модель `PCA + K-Means` (как в `003_user_clustering.ipynb`) обучается строго на
    `Train` (`июнь–сентябрь`). Для каждого целевого месяца `m ∈ {7, 8, 9, 10, 11}`
    профиль пользователя вычисляется исключительно по завершённым месяцам `< m`,
    исключая окно сбоя сбора октября при расчёте профиля для ноября.
    """
    month_specs: list[
        tuple[int, datetime, datetime, tuple[datetime, datetime] | None]
    ] = [
        (6, datetime(2014, 6, 1), datetime(2014, 7, 1), None),
        (7, datetime(2014, 7, 1), datetime(2014, 8, 1), None),
        (8, datetime(2014, 8, 1), datetime(2014, 9, 1), None),
        (9, datetime(2014, 9, 1), datetime(2014, 10, 1), None),
        (
            10,
            datetime(2014, 10, 1),
            datetime(2014, 11, 1),
            (splits.blackout_start, splits.blackout_end),
        ),
    ]
    lf = sessions.lazy()
    m_raw: dict[int, pl.DataFrame] = {
        m: extract_user_features(
            lf, stations, window_start=w0, cutoff_time=w1, exclude_window=ew
        )
        for m, w0, w1, ew in month_specs
    }
    train_months = (6, 7, 8, 9)
    train_pool_raw = pl.concat(
        [m_raw[m] for m in train_months if not m_raw[m].is_empty()]
    )
    eb_priors = fit_empirical_bayes_priors(
        train_pool_raw, min_geo_events=min_geo_events
    )
    m_eb: dict[int, pl.DataFrame] = {
        m: apply_empirical_bayes_smoothing(df, eb_priors) for m, df in m_raw.items()
    }
    core_tr = pl.concat(
        [m_eb[m] for m in train_months if not m_eb[m].is_empty()]
    ).filter(pl.col("geo_events") >= min_geo_events)
    if core_tr.is_empty():
        core_tr = pl.concat(
            [m_eb[m] for m in train_months if not m_eb[m].is_empty()]
        ).filter(pl.col("geo_events") >= 1)

    def _to_raw_mat(frame: pl.DataFrame) -> np.ndarray:
        arrays: list[np.ndarray] = []
        for col in BEHAVIOR_COLUMNS:
            arr = frame[col].to_numpy().astype(np.float64)
            if col in LOG_COLUMNS:
                arr = np.where(np.isnan(arr), np.nan, np.log1p(np.maximum(arr, 0.0)))
            arrays.append(arr)
        return np.column_stack(arrays)

    x0 = _to_raw_mat(core_tr)
    meds = np.where(np.all(np.isnan(x0), axis=0), 0.0, np.nanmedian(x0, axis=0))
    hw_idx = BEHAVIOR_COLUMNS.index("work_offwork_km")
    oth_idx = [i for i in range(len(BEHAVIOR_COLUMNS)) if i != hw_idx]
    obs = ~np.isnan(x0[:, hw_idx])
    hw_reg: Ridge | None = None
    if int(obs.sum()) >= 2:
        x_obs = np.where(
            np.isnan(x0[obs][:, oth_idx]), meds[oth_idx], x0[obs][:, oth_idx]
        )
        hw_reg = Ridge(alpha=1.0).fit(x_obs, x0[obs, hw_idx])

    def _impute(mat: np.ndarray) -> np.ndarray:
        out = mat.copy()
        if hw_reg is not None:
            miss = np.isnan(out[:, hw_idx])
            if miss.any():
                x_pred = np.where(
                    np.isnan(out[miss][:, oth_idx]),
                    meds[oth_idx],
                    out[miss][:, oth_idx],
                )
                out[miss, hw_idx] = np.maximum(hw_reg.predict(x_pred), 0.0)
        return np.where(np.isnan(out), meds, out)

    xi = _impute(x0)
    lo, hi = np.quantile(xi, list(winsor_quantiles), axis=0)
    scaler = StandardScaler().fit(np.clip(xi, lo, hi))
    n_eff_k = min(n_clusters, max(1, len(core_tr)))
    pca = PCA(
        n_components=pca_variance
        if len(core_tr) >= len(BEHAVIOR_COLUMNS)
        else min(len(core_tr), len(BEHAVIOR_COLUMNS)),
        random_state=seed,
    ).fit(scaler.transform(np.clip(xi, lo, hi)))

    def _transform(frame: pl.DataFrame) -> np.ndarray:
        return np.asarray(
            pca.transform(
                scaler.transform(np.clip(_impute(_to_raw_mat(frame)), lo, hi))
            ),
            dtype=np.float64,
        )

    z_tr = _transform(core_tr)
    km = KMeans(n_clusters=n_eff_k, n_init=30, random_state=seed).fit(z_tr)
    counts = np.bincount(
        np.asarray(km.predict(z_tr), dtype=np.int32), minlength=n_eff_k
    )
    ranked = sorted(range(n_eff_k), key=lambda c: (-int(counts[c]), c))
    cid_map = {int(old): new for new, old in enumerate(ranked)}
    act_quantiles = np.quantile(
        core_tr["online_min_per_active_day"].to_numpy().astype(np.float64),
        [1.0 / 3.0, 2.0 / 3.0],
    )

    tr_prof = (
        core_tr.with_columns(
            pl.Series(
                "cluster_id",
                [cid_map[int(c)] for c in km.predict(z_tr)],
                dtype=pl.Int32,
            )
        )
        .group_by("cluster_id")
        .agg(*[pl.col(c).median() for c in BEHAVIOR_COLUMNS])
    )
    seg_names = {
        **_name_behavioral_clusters(tr_prof),
        -1: "Координаты отсутствуют (unlocated)",
        -2: "Нет завершённого прошлого месяца",
    }

    z_cols = [f"z{i}" for i in range(z_tr.shape[1])]
    lag_tables: list[pl.DataFrame] = []
    for target_month in (7, 8, 9, 10, 11):
        prior_months = [m for m in (6, 7, 8, 9, 10) if m < target_month]
        non_empty_eb = [m_eb[m] for m in prior_months if not m_eb[m].is_empty()]
        non_empty_raw = [m_raw[m] for m in prior_months if not m_raw[m].is_empty()]
        if not non_empty_raw:
            continue
        sub_eb = pl.concat(non_empty_eb)
        sub_raw = pl.concat(non_empty_raw)
        u_act = (
            sub_raw.group_by("user_id")
            .agg(
                pl.col("online_min_per_active_day").median().alias("cl_online_min_day"),
                pl.col("median_episode_sec").median().alias("cl_med_ep_sec"),
                pl.col("handovers_per_online_hour").median().alias("cl_ho_rate"),
                pl.col("night_online_share").median().alias("cl_night_sh"),
                pl.col("workday_online_share").median().alias("cl_work_sh"),
            )
            .sort("user_id")
        )
        loc = sub_eb.filter(pl.col("geo_events") >= 1)
        if not loc.is_empty():
            emb = (
                loc.select("user_id", "geo_events")
                .hstack(pl.DataFrame(_transform(loc), schema=z_cols))
                .group_by("user_id")
                .agg(
                    pl.col("geo_events").max().alias("max_geo"),
                    *[
                        (
                            (
                                pl.col(z) * pl.col("geo_events").cast(pl.Float64).sqrt()
                            ).sum()
                            / pl.col("geo_events").cast(pl.Float64).sqrt().sum()
                        ).alias(z)
                        for z in z_cols
                    ],
                )
                .sort("user_id")
            )
            z_m = emb.select(z_cols).to_numpy()
            preds = np.array([cid_map[int(c)] for c in km.predict(z_m)], dtype=np.int32)
            dists_canon = np.linalg.norm(
                z_m[:, None, :] - km.cluster_centers_[None, :, :], axis=2
            )[:, ranked]
            dist_cols = [
                pl.Series(
                    f"prior_cl_dist_{c}",
                    dists_canon[:, c] if c < n_eff_k else np.full(len(emb), np.nan),
                    dtype=pl.Float32,
                )
                for c in range(n_clusters)
            ]
            emb_lookup = emb.select(
                "user_id",
                pl.Series("prior_cluster_id", preds, dtype=pl.Int32),
                (pl.col("max_geo") >= min_geo_events)
                .cast(pl.Int8)
                .alias("prior_cl_high_conf"),
                *dist_cols,
            )
            joined = u_act.join(emb_lookup, on="user_id", how="left")
        else:
            joined = u_act.with_columns(
                pl.lit(-1, dtype=pl.Int32).alias("prior_cluster_id"),
                pl.lit(0, dtype=pl.Int8).alias("prior_cl_high_conf"),
                *[
                    pl.lit(None, dtype=pl.Float32).alias(f"prior_cl_dist_{c}")
                    for c in range(n_clusters)
                ],
            )
        act_tiers = np.digitize(
            joined["cl_online_min_day"].to_numpy().astype(np.float64),
            act_quantiles,
            right=True,
        ).astype(np.int8)
        lag_tables.append(
            joined.with_columns(
                pl.col("prior_cluster_id").fill_null(-1).cast(pl.Int32),
                pl.col("prior_cl_high_conf").fill_null(0).cast(pl.Int8),
                pl.Series("prior_activity_tier", act_tiers, dtype=pl.Int8),
                pl.lit(target_month, dtype=pl.Int32).alias("target_month"),
            )
        )

    lag_df = pl.concat(lag_tables, how="vertical") if lag_tables else pl.DataFrame()
    return lag_df, seg_names


def join_causal_clusters(
    features: pl.DataFrame,
    lag_clusters: pl.DataFrame,
    *,
    n_clusters: int = 5,
) -> pl.DataFrame:
    """Присоединяет лаговые кластеры пользователей по `(user_id, target_month)`."""
    if lag_clusters.is_empty():
        return features.with_columns(
            pl.lit(-2, dtype=pl.Int32).alias("prior_cluster_id"),
            pl.lit(0, dtype=pl.Int8).alias("prior_cl_high_conf"),
            pl.lit(-1, dtype=pl.Int8).alias("prior_activity_tier"),
            *[
                pl.lit(None, dtype=pl.Float32).alias(f"prior_cl_dist_{c}")
                for c in range(n_clusters)
            ],
            pl.lit(None, dtype=pl.Float64).alias("cl_online_min_day"),
            pl.lit(None, dtype=pl.Float64).alias("cl_med_ep_sec"),
            pl.lit(None, dtype=pl.Float64).alias("cl_ho_rate"),
            pl.lit(None, dtype=pl.Float64).alias("cl_night_sh"),
            pl.lit(None, dtype=pl.Float64).alias("cl_work_sh"),
        )
    return features.join(
        lag_clusters, on=["user_id", "target_month"], how="left"
    ).with_columns(
        pl.col("prior_cluster_id").fill_null(-2).cast(pl.Int32),
        pl.col("prior_cl_high_conf").fill_null(0).cast(pl.Int8),
        pl.col("prior_activity_tier").fill_null(-1).cast(pl.Int8),
    )


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Считает единый набор метрик прогноза длительности в секундах."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)
    if len(yt) == 0:
        return {
            "n": 0,
            "mae": 0.0,
            "medae": 0.0,
            "rmse": 0.0,
            "rmsle": 0.0,
            "r2": 0.0,
            "bias": 0.0,
        }
    return {
        "n": len(yt),
        "mae": float(mean_absolute_error(yt, yp)),
        "medae": float(median_absolute_error(yt, yp)),
        "rmse": float(root_mean_squared_error(yt, yp)),
        "rmsle": float(np.sqrt(np.mean((np.log1p(yt) - np.log1p(yp)) ** 2))),
        "r2": float(r2_score(yt, yp)) if float(np.var(yt)) > 1e-12 else 0.0,
        "bias": float(np.mean(yp - yt)),
    }


def evaluate_duration_slices(
    df: pl.DataFrame,
    y_pred_baseline: np.ndarray,
    y_pred_model: np.ndarray,
    *,
    train_users: set[str],
    long_threshold_sec: float,
) -> pl.DataFrame:
    """Сравнивает baseline и модель на одинаковых срезах (длинные, холодные, 3ч, -1)."""
    y_true = df["duration_sec"].to_numpy().astype(np.float64)
    in_train = df["user_id"].is_in(list(train_users)).to_numpy()
    is_capped = df["is_capped_3h"].to_numpy().astype(bool)
    is_over = df["is_over_3h"].to_numpy().astype(bool)
    near_cut = df["sec_to_tariff_rollover"].to_numpy() <= 1800
    unk_st = df["station_id"].to_numpy() == -1

    slices: list[tuple[str, np.ndarray]] = [
        ("Все сессии", np.ones(len(y_true), dtype=bool)),
        (
            f"Длинные сессии (>= {round(long_threshold_sec)} с, p90 Train)",
            y_true >= long_threshold_sec,
        ),
        ("Потолок ~3 ч (is_capped_3h)", is_capped),
        ("Свыше 3 ч (is_over_3h)", is_over),
        ("Нулевые сессии (duration_sec == 0)", y_true == 0),
        ("Вблизи срезов 07:00/23:00 (<= 30 мин)", near_cut),
        ("Холодные пользователи (не было в Train)", ~in_train),
        ("Тёплые пользователи (были в Train)", in_train),
        ("Неизвестная БС (station_id == -1)", unk_st),
        ("Известная БС (station_id >= 0)", ~unk_st),
    ]
    rows: list[dict[str, object]] = []
    for name, mask in slices:
        n_sub = int(mask.sum())
        if n_sub == 0:
            continue
        mb = compute_regression_metrics(y_true[mask], y_pred_baseline[mask])
        mm = compute_regression_metrics(y_true[mask], y_pred_model[mask])
        gain_pct = (
            100.0 * (mb["mae"] - mm["mae"]) / mb["mae"] if mb["mae"] > 1e-9 else 0.0
        )
        rows.append(
            {
                "Срез": name,
                "n": n_sub,
                "Доля, %": round(100.0 * n_sub / len(y_true), 2),
                "Baseline MAE, с": round(mb["mae"], 1),
                "Model MAE, с": round(mm["mae"], 1),
                "Δ MAE, %": round(gain_pct, 1),
                "Baseline MedAE, с": round(mb["medae"], 1),
                "Model MedAE, с": round(mm["medae"], 1),
                "Baseline RMSLE": round(mb["rmsle"], 4),
                "Model RMSLE": round(mm["rmsle"], 4),
            }
        )
    return pl.DataFrame(rows)
