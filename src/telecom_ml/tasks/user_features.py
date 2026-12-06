"""Поведенческие признаки абонентов из очищенного журнала сессий."""

from datetime import datetime

import polars as pl

EARTH_RADIUS_KM = 6371.0088


FEATURE_COLUMNS: tuple[str, ...] = (
    "top1_station_share",
    "top2_station_share",
    "norm_station_entropy",
    "stations_per_active_day",
    "radius_of_gyration_km",
    "handover_rate",
    "median_handover_km",
    "night_share",
    "morning_share",
    "evening_share",
    "weekend_share",
    "sessions_per_active_day",
    "median_duration_sec",
)


USER_FEATURE_SCHEMA: dict[str, pl.DataType] = {
    "user_id": pl.String(),
    "n_sessions": pl.UInt32(),
    "known_sessions": pl.UInt32(),
    "active_days": pl.UInt32(),
    "unique_stations": pl.UInt32(),
    "primary_station_id": pl.Int32(),
    "primary_lat": pl.Float64(),
    "primary_lon": pl.Float64(),
    "unknown_station_share": pl.Float64(),
    "day_share": pl.Float64(),
    **dict.fromkeys(FEATURE_COLUMNS, pl.Float64()),
}


def _haversine_expr(
    lat1: pl.Expr, lon1: pl.Expr, lat2: pl.Expr, lon2: pl.Expr
) -> pl.Expr:
    lat1_rad = lat1.radians()
    lat2_rad = lat2.radians()
    dlat = (lat2 - lat1).radians()
    dlon = (lon2 - lon1).radians()
    a = (dlat / 2.0).sin().pow(2) + lat1_rad.cos() * lat2_rad.cos() * (
        dlon / 2.0
    ).sin().pow(2)
    return 2.0 * EARTH_RADIUS_KM * a.clip(0.0, 1.0).sqrt().arcsin()


def effective_station_coordinates(
    stations: pl.DataFrame | pl.LazyFrame,
) -> pl.LazyFrame:
    lf = stations.lazy()
    schema_names = set(lf.collect_schema().names())
    has_imputed = "imputed_lat" in schema_names and "imputed_lon" in schema_names
    eff_lat = (
        pl.when(pl.col("is_valid_shanghai_coord"))
        .then(pl.col("latitude"))
        .otherwise(pl.col("imputed_lat"))
        if has_imputed
        else pl.when(pl.col("is_valid_shanghai_coord"))
        .then(pl.col("latitude"))
        .otherwise(None)
    )
    eff_lon = (
        pl.when(pl.col("is_valid_shanghai_coord"))
        .then(pl.col("longitude"))
        .otherwise(pl.col("imputed_lon"))
        if has_imputed
        else pl.when(pl.col("is_valid_shanghai_coord"))
        .then(pl.col("longitude"))
        .otherwise(None)
    )
    return lf.select(
        pl.col("station_id").cast(pl.Int32),
        eff_lat.alias("eff_lat"),
        eff_lon.alias("eff_lon"),
    )


def extract_user_features(
    sessions: pl.DataFrame | pl.LazyFrame,
    stations: pl.DataFrame | pl.LazyFrame,
    *,
    cutoff_time: datetime | None = None,
) -> pl.DataFrame:
    """Считает признаки по сессиям, начавшимся до cutoff_time."""
    st_coords = effective_station_coordinates(stations)
    lf = sessions.lazy().select(
        "user_id", "start_time", "end_time", "duration_sec", "station_id"
    )
    if cutoff_time is not None:
        lf = lf.filter(pl.col("start_time") < cutoff_time)
    enriched = (
        lf.join(st_coords, on="station_id", how="left")
        .with_columns(
            pl.col("start_time").dt.date().alias("day"),
            pl.col("start_time").dt.hour().alias("hour"),
            (pl.col("start_time").dt.weekday() >= 6).alias("is_weekend"),
        )
        .collect()
    )
    if enriched.is_empty():
        return pl.DataFrame(schema=USER_FEATURE_SCHEMA)

    if cutoff_time is not None:
        clipped_dur = (
            (pl.lit(cutoff_time) - pl.col("start_time"))
            .dt.total_seconds()
            .clip(lower_bound=0)
            .cast(pl.Float64)
        )
        completed_med = (
            pl.col("duration_sec")
            .filter(pl.col("end_time") <= cutoff_time)
            .median()
            .cast(pl.Float64)
        )
        median_dur_expr = pl.coalesce([completed_med, clipped_dur.median()]).alias(
            "median_duration_sec"
        )
    else:
        median_dur_expr = (
            pl.col("duration_sec")
            .median()
            .cast(pl.Float64)
            .alias("median_duration_sec")
        )

    base = (
        enriched.group_by("user_id")
        .agg(
            pl.len().cast(pl.UInt32).alias("n_sessions"),
            (pl.col("station_id") >= 0).sum().cast(pl.UInt32).alias("known_sessions"),
            pl.col("day").n_unique().cast(pl.UInt32).alias("active_days"),
            (pl.col("station_id") == -1).mean().alias("unknown_station_share"),
            pl.col("hour").is_between(0, 5).mean().alias("night_share"),
            pl.col("hour").is_between(6, 11).mean().alias("morning_share"),
            pl.col("hour").is_between(12, 17).mean().alias("day_share"),
            pl.col("hour").is_between(18, 23).mean().alias("evening_share"),
            pl.col("is_weekend").mean().alias("weekend_share"),
            median_dur_expr,
        )
        .with_columns(
            (
                pl.col("n_sessions").cast(pl.Float64)
                / pl.col("active_days").cast(pl.Float64)
            ).alias("sessions_per_active_day")
        )
    )

    known = enriched.filter(
        (pl.col("station_id") >= 0)
        & pl.col("eff_lat").is_not_null()
        & pl.col("eff_lon").is_not_null()
    )
    daily_stations = (
        enriched.group_by("user_id", "day")
        .agg(
            pl.col("station_id")
            .filter(
                (pl.col("station_id") >= 0)
                & pl.col("eff_lat").is_not_null()
                & pl.col("eff_lon").is_not_null()
            )
            .n_unique()
            .alias("stations_per_active_day")
        )
        .group_by("user_id")
        .agg(pl.col("stations_per_active_day").mean())
    )
    st_counts = known.group_by("user_id", "station_id", "eff_lat", "eff_lon").len()
    st_totals = st_counts.group_by("user_id").agg(
        pl.col("len").sum().alias("valid_geo_sessions"),
        pl.col("station_id").n_unique().cast(pl.UInt32).alias("unique_stations"),
    )
    st_probs = (
        st_counts.join(st_totals, on="user_id")
        .with_columns(
            (
                pl.col("len").cast(pl.Float64)
                / pl.col("valid_geo_sessions").cast(pl.Float64)
            ).alias("prob")
        )
        .sort(
            ["user_id", "prob", "station_id"],
            descending=[False, True, False],
        )
    )
    spatial = (
        st_probs.group_by("user_id", maintain_order=True)
        .agg(
            pl.col("station_id").first().cast(pl.Int32).alias("primary_station_id"),
            pl.col("eff_lat").first().alias("primary_lat"),
            pl.col("eff_lon").first().alias("primary_lon"),
            pl.col("prob").first().alias("top1_station_share"),
            pl.col("prob").head(2).sum().alias("top2_station_share"),
            (-pl.col("prob") * pl.col("prob").log()).sum().alias("raw_entropy"),
            pl.col("unique_stations").first().alias("unique_stations"),
        )
        .with_columns(
            pl.when(pl.col("unique_stations") > 1)
            .then(
                (
                    pl.col("raw_entropy")
                    / pl.col("unique_stations").cast(pl.Float64).log()
                ).clip(0.0, 1.0)
            )
            .otherwise(0.0)
            .alias("norm_station_entropy")
        )
        .drop("raw_entropy")
    )

    centers = known.group_by("user_id").agg(
        pl.col("eff_lat").mean().alias("center_lat"),
        pl.col("eff_lon").mean().alias("center_lon"),
    )
    rog = (
        known.join(centers, on="user_id")
        .with_columns(
            _haversine_expr(
                pl.col("eff_lat"),
                pl.col("eff_lon"),
                pl.col("center_lat"),
                pl.col("center_lon"),
            )
            .pow(2)
            .alias("dist_sq")
        )
        .group_by("user_id")
        .agg(pl.col("dist_sq").mean().sqrt().alias("radius_of_gyration_km"))
    )

    # Схлопываем синхронные старты без end_time; неоднозначные мульти-БС = -1.
    collapsed = (
        enriched.group_by("user_id", "start_time")
        .agg(
            pl.when(pl.col("station_id").n_unique() == 1)
            .then(pl.col("station_id").first())
            .otherwise(pl.lit(-1, dtype=pl.Int32))
            .alias("station_id"),
            pl.when(pl.col("station_id").n_unique() == 1)
            .then(pl.col("eff_lat").first())
            .otherwise(None)
            .alias("eff_lat"),
            pl.when(pl.col("station_id").n_unique() == 1)
            .then(pl.col("eff_lon").first())
            .otherwise(None)
            .alias("eff_lon"),
        )
        .sort("user_id", "start_time")
    )
    transitions = (
        collapsed.with_columns(
            pl.col("station_id").shift(1).over("user_id").alias("prev_st"),
            pl.col("eff_lat").shift(1).over("user_id").alias("prev_lat"),
            pl.col("eff_lon").shift(1).over("user_id").alias("prev_lon"),
        )
        .filter(
            (pl.col("station_id") >= 0)
            & (pl.col("prev_st") >= 0)
            & pl.col("eff_lat").is_not_null()
            & pl.col("prev_lat").is_not_null()
        )
        .with_columns(
            (pl.col("station_id") != pl.col("prev_st")).alias("is_switch"),
            _haversine_expr(
                pl.col("prev_lat"),
                pl.col("prev_lon"),
                pl.col("eff_lat"),
                pl.col("eff_lon"),
            ).alias("step_km"),
        )
        .group_by("user_id")
        .agg(
            pl.col("is_switch").mean().alias("handover_rate"),
            pl.col("step_km")
            .filter(pl.col("is_switch"))
            .median()
            .fill_null(0.0)
            .alias("median_handover_km"),
        )
    )

    return (
        base.join(spatial, on="user_id", how="left")
        .join(rog, on="user_id", how="left")
        .join(transitions, on="user_id", how="left")
        .join(daily_stations, on="user_id", how="left")
        .with_columns(
            pl.col("unique_stations").fill_null(0).cast(pl.UInt32),
            pl.col("primary_station_id").fill_null(-1).cast(pl.Int32),
            pl.col("top1_station_share").fill_null(1.0),
            pl.col("top2_station_share").fill_null(1.0),
            pl.col("norm_station_entropy").fill_null(0.0),
            pl.when(pl.col("unique_stations").fill_null(0) > 1)
            .then(pl.col("radius_of_gyration_km").fill_null(0.0))
            .otherwise(0.0)
            .alias("radius_of_gyration_km"),
            pl.col("handover_rate").fill_null(0.0),
            pl.col("median_handover_km").fill_null(0.0),
        )
        .select(list(USER_FEATURE_SCHEMA.keys()))
        .sort("user_id")
    )
