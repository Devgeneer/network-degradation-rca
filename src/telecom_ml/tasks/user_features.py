"""Поведенческие признаки абонентов из очищенного журнала сессий."""

from datetime import datetime

import polars as pl

EARTH_RADIUS_KM = 6371.0088

CANDIDATE_BEHAVIOR_COLUMNS: tuple[str, ...] = (
    "radius_of_gyration_km",
    "returner_index",
    "top1_station_share",
    "norm_station_entropy",
    "work_offwork_km",
    "handovers_per_online_hour",
    "median_episode_sec",
    "workday_online_share",
    "evening_online_share",
    "night_online_share",
    "weekend_online_share",
)

BEHAVIOR_COLUMNS: tuple[str, ...] = (
    "radius_of_gyration_km",
    "top1_station_share",
    "work_offwork_km",
    "handovers_per_online_hour",
    "median_episode_sec",
    "workday_online_share",
    "evening_online_share",
    "night_online_share",
)

INTENSITY_COLUMNS: tuple[str, ...] = (
    "episodes_per_active_day",
    "online_min_per_active_day",
)

LOG_COLUMNS: frozenset[str] = frozenset(
    {
        "radius_of_gyration_km",
        "work_offwork_km",
        "handovers_per_online_hour",
        "median_episode_sec",
        "episodes_per_active_day",
        "online_min_per_active_day",
    }
)

SHARE_SPECS: tuple[tuple[str, str, float], ...] = (
    ("top1_station_share", "geo_events", 5.0),
    ("returner_index", "geo_events", 5.0),
    ("norm_station_entropy", "geo_events", 5.0),
    ("anchor_day_return_rate", "geo_active_days", 3.0),
    ("active_handover_rate", "n_transitions", 5.0),
    ("night_online_share", "n_episodes", 5.0),
    ("workday_online_share", "n_episodes", 5.0),
    ("morning_online_share", "n_episodes", 5.0),
    ("day_online_share", "n_episodes", 5.0),
    ("evening_online_share", "n_episodes", 5.0),
    ("weekend_online_share", "n_episodes", 5.0),
    ("overlap_session_share", "n_sessions", 5.0),
    ("capped_3h_share", "n_sessions", 5.0),
    ("zero_ping_share", "n_sessions", 5.0),
)

HO_PRIOR_EXPOSURE_HOURS = 0.5
HO_PRIOR_KEY = "__ho_rate_prior__"

USER_FEATURE_SCHEMA: dict[str, pl.DataType] = {
    "user_id": pl.String(),
    "n_sessions": pl.UInt32(),
    "n_episodes": pl.UInt32(),
    "known_sessions": pl.UInt32(),
    "geo_events": pl.UInt32(),
    "active_days": pl.UInt32(),
    "geo_active_days": pl.UInt32(),
    "unique_stations": pl.UInt32(),
    "n_transitions": pl.UInt32(),
    "n_active_handovers": pl.UInt32(),
    "primary_station_id": pl.Int32(),
    "primary_lat": pl.Float64(),
    "primary_lon": pl.Float64(),
    "unknown_station_share": pl.Float64(),
    "total_online_sec": pl.Float64(),
    "geo_online_hours": pl.Float64(),
    "rog2_km": pl.Float64(),
    "top2_station_share": pl.Float64(),
    "top1_top2_distance_km": pl.Float64(),
    "anchor_day_return_rate": pl.Float64(),
    "stations_per_geo_day": pl.Float64(),
    "any_switch_rate": pl.Float64(),
    "active_handover_rate": pl.Float64(),
    "active_handover_km": pl.Float64(),
    "morning_online_share": pl.Float64(),
    "day_online_share": pl.Float64(),
    "capped_3h_share": pl.Float64(),
    "overlap_session_share": pl.Float64(),
    "zero_ping_share": pl.Float64(),
    **dict.fromkeys(CANDIDATE_BEHAVIOR_COLUMNS, pl.Float64()),
    **dict.fromkeys(INTENSITY_COLUMNS, pl.Float64()),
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


def _slice_overlap_expr(lo_sec: int, hi_sec: int) -> pl.Expr:
    upper = pl.when(pl.col("s1") < hi_sec).then(pl.col("s1")).otherwise(hi_sec)
    lower = pl.when(pl.col("s0") > lo_sec).then(pl.col("s0")).otherwise(lo_sec)
    return (upper - lower).clip(lower_bound=0)


def _last_active_day_expr(start_col: str, end_col: str) -> pl.Expr:
    s_day = pl.col(start_col).dt.truncate("1d")
    e_day = pl.col(end_col).dt.truncate("1d")
    return (
        pl.when(pl.col(end_col) <= pl.col(start_col))
        .then(s_day)
        .when(pl.col(end_col) == e_day)
        .then(e_day - pl.duration(days=1))
        .otherwise(e_day)
    )


def extract_user_features(
    sessions: pl.DataFrame | pl.LazyFrame,
    stations: pl.DataFrame | pl.LazyFrame,
    *,
    window_start: datetime | None = None,
    cutoff_time: datetime | None = None,
    exclude_window: tuple[datetime, datetime] | None = None,
) -> pl.DataFrame:
    """Извлекает каузальные пространственно-временные признаки абонентов."""
    if (
        window_start is not None
        and cutoff_time is not None
        and window_start >= cutoff_time
    ):
        return pl.DataFrame(schema=USER_FEATURE_SCHEMA)

    st_coords = effective_station_coordinates(stations)
    lf = sessions.lazy().select("user_id", "start_time", "end_time", "station_id")
    if cutoff_time is not None:
        lf = lf.filter(pl.col("start_time") < cutoff_time)
    if window_start is not None:
        lf = lf.filter(
            (pl.col("start_time") >= window_start) | (pl.col("end_time") > window_start)
        )

    completed_expr = (
        (pl.col("end_time") <= cutoff_time) if cutoff_time is not None else pl.lit(True)
    )
    causal_end_expr = (
        pl.when(pl.col("end_time") < cutoff_time)
        .then(pl.col("end_time"))
        .otherwise(pl.lit(cutoff_time))
        if cutoff_time is not None
        else pl.col("end_time")
    )
    lf = (
        lf.with_columns(
            completed_expr.alias("is_completed"),
            pl.max_horizontal(causal_end_expr, pl.col("start_time")).alias("end_time"),
        )
        .with_columns(
            (pl.col("end_time") - pl.col("start_time"))
            .dt.total_seconds()
            .clip(lower_bound=0)
            .alias("obs_dur")
        )
        .with_row_index("_sess_id")
    )

    if exclude_window is not None:
        b_start, b_end = exclude_window
        if b_start < b_end:
            in_excl_start = (pl.col("start_time") >= b_start) & (
                pl.col("start_time") < b_end
            )
            in_excl_end = (pl.col("end_time") > b_start) & (pl.col("end_time") <= b_end)
            lf = lf.with_columns(
                (pl.col("is_completed") & (~in_excl_start) & (~in_excl_end)).alias(
                    "is_completed"
                )
            )
            part_pre = lf.filter(pl.col("start_time") < b_start).with_columns(
                pl.min_horizontal("end_time", pl.lit(b_start)).alias("end_time"),
            )
            part_post = lf.filter(
                (pl.col("start_time") >= b_end) | (pl.col("end_time") > b_end)
            ).with_columns(
                pl.max_horizontal("start_time", pl.lit(b_end)).alias("start_time"),
            )
            lf = pl.concat([part_pre, part_post], how="vertical")
            if cutoff_time is not None:
                lf = lf.filter(pl.col("start_time") < cutoff_time)
            if window_start is not None:
                lf = lf.filter(
                    (pl.col("start_time") >= window_start)
                    | (pl.col("end_time") > window_start)
                )

    eff_start_expr = (
        pl.max_horizontal("start_time", pl.lit(window_start))
        if window_start is not None
        else pl.col("start_time")
    )
    df = (
        lf.join(st_coords, on="station_id", how="left")
        .with_columns(eff_start_expr.alias("eff_start"))
        .with_columns(
            pl.max_horizontal("end_time", "eff_start").alias("eff_end"),
        )
        .with_columns(
            (pl.col("eff_end") - pl.col("eff_start"))
            .dt.total_seconds()
            .clip(lower_bound=0)
            .alias("eff_dur"),
            pl.col("eff_start").dt.date().alias("day"),
            pl.col("eff_start").dt.hour().alias("hour"),
            (pl.col("eff_start").dt.weekday() >= 6).alias("is_wknd"),
            (
                (pl.col("station_id") >= 0)
                & pl.col("eff_lat").is_not_null()
                & pl.col("eff_lon").is_not_null()
            ).alias("has_coords"),
        )
        .sort(["user_id", "eff_start", "eff_end"], descending=[False, False, True])
        .with_columns(
            (pl.int_range(0, pl.len()).over("user_id", "_sess_id") == 0).alias(
                "is_primary_frag"
            )
        )
        .collect()
    )
    if df.is_empty():
        return pl.DataFrame(schema=USER_FEATURE_SCHEMA)

    merged = (
        df.with_columns(
            pl.col("eff_end").cum_max().shift(1).over("user_id").alias("prev_max_end"),
            pl.col("eff_start").shift(1).over("user_id").alias("prev_eff_start"),
        )
        .with_columns(
            (
                pl.col("prev_max_end").is_null()
                | (pl.col("eff_start") > pl.col("prev_max_end"))
            ).alias("is_new_ep"),
            (
                pl.col("prev_max_end").is_not_null()
                & (
                    (pl.col("eff_start") < pl.col("prev_max_end"))
                    | (pl.col("eff_start") == pl.col("prev_eff_start"))
                )
            ).alias("is_overlap"),
        )
        .with_columns(pl.col("is_new_ep").cum_sum().over("user_id").alias("ep_id"))
    )

    active_day_counts = (
        df.select(
            "user_id",
            pl.datetime_ranges(
                pl.col("eff_start").dt.truncate("1d"),
                _last_active_day_expr("eff_start", "eff_end"),
                interval="1d",
            ).alias("act_day"),
        )
        .explode("act_day", empty_as_null=True)
        .group_by("user_id")
        .agg(pl.col("act_day").n_unique().cast(pl.UInt32).alias("active_days"))
    )

    raw_stats = (
        merged.group_by("user_id", "_sess_id")
        .agg(
            pl.col("is_overlap").any().alias("is_overlap"),
            (pl.col("is_completed").first() & (pl.col("obs_dur").first() == 0)).alias(
                "is_zero_ping"
            ),
            (
                pl.col("is_completed").first()
                & pl.col("obs_dur").first().is_between(10795, 10805)
            ).alias("is_capped_3h"),
            pl.col("has_coords").first().alias("has_coords"),
        )
        .group_by("user_id")
        .agg(
            pl.len().cast(pl.UInt32).alias("n_sessions"),
            pl.col("is_overlap").mean().alias("overlap_session_share"),
            pl.col("is_zero_ping").mean().alias("zero_ping_share"),
            pl.col("is_capped_3h").mean().alias("capped_3h_share"),
            pl.col("has_coords").sum().cast(pl.UInt32).alias("known_sessions"),
            (~pl.col("has_coords")).mean().alias("unknown_station_share"),
        )
        .join(active_day_counts, on="user_id")
    )

    episodes = (
        merged.group_by("user_id", "ep_id")
        .agg(
            pl.col("eff_start").min().alias("ep_start"),
            pl.col("eff_end").max().alias("ep_end"),
        )
        .with_columns(
            (pl.col("ep_end") - pl.col("ep_start")).dt.total_seconds().alias("ep_dur"),
        )
    )
    ep_summary = episodes.group_by("user_id").agg(
        pl.len().cast(pl.UInt32).alias("n_episodes"),
        pl.col("ep_dur").sum().cast(pl.Float64).alias("total_online_sec"),
        pl.col("ep_dur").median().cast(pl.Float64).alias("median_episode_sec"),
    )

    ep_days = (
        episodes.with_columns(
            pl.datetime_ranges(
                pl.col("ep_start").dt.truncate("1d"),
                _last_active_day_expr("ep_start", "ep_end"),
                interval="1d",
            ).alias("day_start")
        )
        .explode("day_start", empty_as_null=True)
        .with_columns(
            (pl.col("ep_start") - pl.col("day_start"))
            .dt.total_seconds()
            .clip(0, 86400)
            .alias("s0"),
            (pl.col("ep_end") - pl.col("day_start"))
            .dt.total_seconds()
            .clip(0, 86400)
            .alias("s1"),
            (pl.col("day_start").dt.weekday() >= 6).alias("is_wknd"),
            pl.col("ep_start").dt.hour().alias("start_hr"),
        )
        .with_columns(
            _slice_overlap_expr(0, 21600).alias("sec_night"),
            _slice_overlap_expr(21600, 43200).alias("sec_morn"),
            _slice_overlap_expr(43200, 64800).alias("sec_day"),
            _slice_overlap_expr(64800, 86400).alias("sec_eve"),
            pl.when(~pl.col("is_wknd"))
            .then(_slice_overlap_expr(32400, 64800))
            .otherwise(0)
            .alias("sec_workday"),
            (pl.col("s1") - pl.col("s0")).alias("sec_slice"),
        )
        .group_by("user_id")
        .agg(
            pl.col("sec_night").sum().alias("sec_night"),
            pl.col("sec_morn").sum().alias("sec_morn"),
            pl.col("sec_day").sum().alias("sec_day"),
            pl.col("sec_eve").sum().alias("sec_eve"),
            pl.col("sec_workday").sum().alias("sec_workday"),
            pl.when(pl.col("is_wknd"))
            .then(pl.col("sec_slice"))
            .otherwise(0)
            .sum()
            .alias("sec_wknd"),
            pl.col("sec_slice").sum().alias("sec_tot"),
            pl.col("start_hr").is_between(0, 5).mean().alias("fb_night"),
            pl.col("start_hr").is_between(6, 11).mean().alias("fb_morn"),
            pl.col("start_hr").is_between(12, 17).mean().alias("fb_day"),
            pl.col("start_hr").is_between(18, 23).mean().alias("fb_eve"),
            ((~pl.col("is_wknd")) & pl.col("start_hr").is_between(9, 17))
            .mean()
            .alias("fb_workday"),
            pl.col("is_wknd").mean().alias("fb_wknd"),
        )
        .select(
            "user_id",
            pl.when(pl.col("sec_tot") > 0)
            .then(pl.col("sec_night") / pl.col("sec_tot"))
            .otherwise(pl.col("fb_night"))
            .alias("night_online_share"),
            pl.when(pl.col("sec_tot") > 0)
            .then(pl.col("sec_morn") / pl.col("sec_tot"))
            .otherwise(pl.col("fb_morn"))
            .alias("morning_online_share"),
            pl.when(pl.col("sec_tot") > 0)
            .then(pl.col("sec_day") / pl.col("sec_tot"))
            .otherwise(pl.col("fb_day"))
            .alias("day_online_share"),
            pl.when(pl.col("sec_tot") > 0)
            .then(pl.col("sec_eve") / pl.col("sec_tot"))
            .otherwise(pl.col("fb_eve"))
            .alias("evening_online_share"),
            pl.when(pl.col("sec_tot") > 0)
            .then(pl.col("sec_workday") / pl.col("sec_tot"))
            .otherwise(pl.col("fb_workday"))
            .alias("workday_online_share"),
            pl.when(pl.col("sec_tot") > 0)
            .then(pl.col("sec_wknd") / pl.col("sec_tot"))
            .otherwise(pl.col("fb_wknd"))
            .alias("weekend_online_share"),
        )
    )

    unambiguous_geo = (pl.col("station_id").n_unique() == 1) & pl.col(
        "has_coords"
    ).all()
    collapsed = (
        df.group_by("user_id", "eff_start")
        .agg(
            pl.col("eff_end").max().alias("eff_end"),
            pl.col("day").first().alias("day"),
            pl.col("hour").first().alias("hour"),
            pl.col("is_wknd").first().alias("is_wknd"),
            pl.when(unambiguous_geo)
            .then(pl.col("station_id").first())
            .otherwise(pl.lit(-1, dtype=pl.Int32))
            .alias("station_id"),
            pl.when(unambiguous_geo)
            .then(pl.col("eff_lat").first())
            .otherwise(None)
            .alias("eff_lat"),
            pl.when(unambiguous_geo)
            .then(pl.col("eff_lon").first())
            .otherwise(None)
            .alias("eff_lon"),
        )
        .sort("user_id", "eff_start")
    )

    known = collapsed.filter(
        (pl.col("station_id") >= 0)
        & pl.col("eff_lat").is_not_null()
        & pl.col("eff_lon").is_not_null()
    )
    known_events = (
        df.filter(pl.col("is_primary_frag"))
        .group_by("user_id", "eff_start")
        .agg(
            pl.col("hour").first().alias("hour"),
            pl.col("is_wknd").first().alias("is_wknd"),
            pl.when(unambiguous_geo)
            .then(pl.col("station_id").first())
            .otherwise(pl.lit(-1, dtype=pl.Int32))
            .alias("station_id"),
            pl.when(unambiguous_geo)
            .then(pl.col("eff_lat").first())
            .otherwise(None)
            .alias("eff_lat"),
            pl.when(unambiguous_geo)
            .then(pl.col("eff_lon").first())
            .otherwise(None)
            .alias("eff_lon"),
        )
        .filter(
            (pl.col("station_id") >= 0)
            & pl.col("eff_lat").is_not_null()
            & pl.col("eff_lon").is_not_null()
        )
    )
    geo_episodes = (
        known.with_columns(
            pl.col("eff_end").cum_max().shift(1).over("user_id").alias("prev_geo_end")
        )
        .with_columns(
            (
                pl.col("prev_geo_end").is_null()
                | (pl.col("eff_start") > pl.col("prev_geo_end"))
            )
            .cum_sum()
            .over("user_id")
            .alias("geo_ep_id")
        )
        .group_by("user_id", "geo_ep_id")
        .agg(
            (pl.col("eff_end").max() - pl.col("eff_start").min())
            .dt.total_seconds()
            .alias("geo_ep_sec")
        )
        .group_by("user_id")
        .agg(
            (pl.col("geo_ep_sec").sum().cast(pl.Float64) / 3600.0).alias(
                "geo_online_hours"
            )
        )
    )
    known_days = known.select(
        "user_id",
        "station_id",
        pl.datetime_ranges(
            pl.col("eff_start").dt.truncate("1d"),
            _last_active_day_expr("eff_start", "eff_end"),
            interval="1d",
        ).alias("g_day"),
    ).explode("g_day", empty_as_null=True)
    geo_days = (
        known_days.group_by("user_id", "g_day")
        .agg(pl.col("station_id").n_unique().alias("day_sts"))
        .group_by("user_id")
        .agg(
            pl.len().cast(pl.UInt32).alias("geo_active_days"),
            pl.col("day_sts").mean().alias("stations_per_geo_day"),
        )
    )
    st_day_counts = known_days.group_by("user_id", "station_id").agg(
        pl.col("g_day").n_unique().alias("st_days")
    )

    st_counts = (
        known_events.group_by("user_id", "station_id", "eff_lat", "eff_lon")
        .agg(pl.len().alias("visits"))
        .join(st_day_counts, on=["user_id", "station_id"], how="left")
        .with_columns(pl.col("st_days").fill_null(1))
    )
    st_tot = st_counts.group_by("user_id").agg(
        pl.col("visits").sum().alias("geo_events"),
        pl.col("station_id").n_unique().cast(pl.UInt32).alias("unique_stations"),
    )
    st_ranked = (
        st_counts.join(st_tot, on="user_id")
        .with_columns(
            (
                pl.col("visits").cast(pl.Float64)
                / pl.col("geo_events").cast(pl.Float64)
            ).alias("prob")
        )
        .sort(["user_id", "prob", "station_id"], descending=[False, True, False])
    )
    spatial = (
        st_ranked.group_by("user_id", maintain_order=True)
        .agg(
            pl.col("station_id").first().cast(pl.Int32).alias("primary_station_id"),
            pl.col("eff_lat").first().alias("primary_lat"),
            pl.col("eff_lon").first().alias("primary_lon"),
            pl.col("visits").first().cast(pl.Float64).alias("n1"),
            pl.col("eff_lat").get(1, null_on_oob=True).alias("lat2"),
            pl.col("eff_lon").get(1, null_on_oob=True).alias("lon2"),
            pl.col("visits")
            .get(1, null_on_oob=True)
            .fill_null(0)
            .cast(pl.Float64)
            .alias("n2"),
            pl.col("st_days").first().alias("top1_days"),
            pl.col("prob").first().alias("top1_station_share"),
            pl.col("prob").head(2).sum().alias("top2_station_share"),
            (-pl.col("prob") * pl.col("prob").log()).sum().alias("raw_ent"),
            pl.col("unique_stations").first().alias("unique_stations"),
            pl.col("geo_events").first().cast(pl.UInt32).alias("geo_events"),
        )
        .with_columns(
            pl.when(pl.col("unique_stations") > 1)
            .then(
                (
                    pl.col("raw_ent") / pl.col("unique_stations").cast(pl.Float64).log()
                ).clip(0.0, 1.0)
            )
            .otherwise(0.0)
            .alias("norm_station_entropy"),
            pl.when(pl.col("lat2").is_not_null())
            .then(
                _haversine_expr(
                    pl.col("primary_lat"),
                    pl.col("primary_lon"),
                    pl.col("lat2"),
                    pl.col("lon2"),
                )
            )
            .otherwise(0.0)
            .alias("top1_top2_distance_km"),
            pl.when(pl.col("lat2").is_not_null())
            .then(
                (pl.col("n1") * pl.col("primary_lat") + pl.col("n2") * pl.col("lat2"))
                / (pl.col("n1") + pl.col("n2"))
            )
            .otherwise(pl.col("primary_lat"))
            .alias("c2_lat"),
            pl.when(pl.col("lat2").is_not_null())
            .then(
                (pl.col("n1") * pl.col("primary_lon") + pl.col("n2") * pl.col("lon2"))
                / (pl.col("n1") + pl.col("n2"))
            )
            .otherwise(pl.col("primary_lon"))
            .alias("c2_lon"),
        )
        .with_columns(
            pl.when(pl.col("lat2").is_not_null())
            .then(
                (
                    (
                        pl.col("n1")
                        * _haversine_expr(
                            pl.col("primary_lat"),
                            pl.col("primary_lon"),
                            pl.col("c2_lat"),
                            pl.col("c2_lon"),
                        ).pow(2)
                        + pl.col("n2")
                        * _haversine_expr(
                            pl.col("lat2"),
                            pl.col("lon2"),
                            pl.col("c2_lat"),
                            pl.col("c2_lon"),
                        ).pow(2)
                    )
                    / (pl.col("n1") + pl.col("n2"))
                ).sqrt()
            )
            .otherwise(0.0)
            .alias("rog2_km")
        )
    )

    work_anchor = (
        known_events.filter((~pl.col("is_wknd")) & pl.col("hour").is_between(9, 17))
        .group_by("user_id")
        .agg(
            pl.col("eff_lat").median().alias("w_lat"),
            pl.col("eff_lon").median().alias("w_lon"),
        )
    )
    offwork_anchor = (
        known_events.filter(
            pl.col("is_wknd") | (pl.col("hour") >= 19) | (pl.col("hour") <= 7)
        )
        .group_by("user_id")
        .agg(
            pl.col("eff_lat").median().alias("h_lat"),
            pl.col("eff_lon").median().alias("h_lon"),
        )
    )
    commute = work_anchor.join(offwork_anchor, on="user_id", how="inner").select(
        "user_id",
        _haversine_expr(
            pl.col("w_lat"), pl.col("w_lon"), pl.col("h_lat"), pl.col("h_lon")
        ).alias("work_offwork_km"),
    )

    centers = known_events.group_by("user_id").agg(
        pl.col("eff_lat").mean().alias("c_lat"),
        pl.col("eff_lon").mean().alias("c_lon"),
    )
    rog = (
        known_events.join(centers, on="user_id")
        .with_columns(
            _haversine_expr(
                pl.col("eff_lat"), pl.col("eff_lon"), pl.col("c_lat"), pl.col("c_lon")
            )
            .pow(2)
            .alias("d2")
        )
        .group_by("user_id")
        .agg(pl.col("d2").mean().sqrt().alias("radius_of_gyration_km"))
    )

    transitions = (
        collapsed.with_columns(
            (
                pl.col("station_id").shift(1).over("user_id").is_null()
                | (
                    pl.col("station_id")
                    != pl.col("station_id").shift(1).over("user_id")
                )
            )
            .cum_sum()
            .over("user_id")
            .alias("st_run_id")
        )
        .with_columns(
            pl.col("eff_end")
            .cum_max()
            .over("user_id", "st_run_id")
            .alias("run_max_end")
        )
        .with_columns(
            pl.col("station_id").shift(1).over("user_id").alias("prev_st"),
            pl.col("run_max_end").shift(1).over("user_id").alias("prev_end"),
            pl.col("eff_lat").shift(1).over("user_id").alias("prev_lat"),
            pl.col("eff_lon").shift(1).over("user_id").alias("prev_lon"),
        )
        .filter(
            (pl.col("station_id") >= 0)
            & (pl.col("prev_st") >= 0)
            & pl.col("eff_lat").is_not_null()
            & pl.col("prev_lat").is_not_null()
            & (
                ~(
                    (pl.col("prev_end") <= exclude_window[0])
                    & (pl.col("eff_start") >= exclude_window[1])
                )
                if (
                    exclude_window is not None and exclude_window[0] < exclude_window[1]
                )
                else pl.lit(True)
            )
        )
        .with_columns(
            (pl.col("eff_start") - pl.col("prev_end"))
            .dt.total_seconds()
            .alias("gap_sec"),
            (pl.col("station_id") != pl.col("prev_st")).alias("is_switch"),
            _haversine_expr(
                pl.col("prev_lat"),
                pl.col("prev_lon"),
                pl.col("eff_lat"),
                pl.col("eff_lon"),
            ).alias("step_km"),
        )
        .with_columns(
            (pl.col("is_switch") & (pl.col("gap_sec") <= 300)).alias("is_active_ho")
        )
        .group_by("user_id")
        .agg(
            pl.len().cast(pl.UInt32).alias("n_transitions"),
            pl.col("is_active_ho").sum().cast(pl.UInt32).alias("n_active_handovers"),
            pl.col("is_switch").mean().alias("any_switch_rate"),
            pl.col("is_active_ho").mean().alias("active_handover_rate"),
            pl.col("step_km")
            .filter(pl.col("is_active_ho"))
            .median()
            .fill_null(0.0)
            .alias("active_handover_km"),
        )
    )

    return (
        raw_stats.join(ep_summary, on="user_id")
        .join(ep_days, on="user_id")
        .join(geo_episodes, on="user_id", how="left")
        .join(geo_days, on="user_id", how="left")
        .join(spatial, on="user_id", how="left")
        .join(commute, on="user_id", how="left")
        .join(rog, on="user_id", how="left")
        .join(transitions, on="user_id", how="left")
        .with_columns(
            pl.col("geo_online_hours").fill_null(0.0),
            pl.col("geo_active_days").fill_null(0).cast(pl.UInt32),
            pl.col("unique_stations").fill_null(0).cast(pl.UInt32),
            pl.col("geo_events").fill_null(0).cast(pl.UInt32),
            pl.col("n_transitions").fill_null(0).cast(pl.UInt32),
            pl.col("n_active_handovers").fill_null(0).cast(pl.UInt32),
            pl.col("primary_station_id").fill_null(-1).cast(pl.Int32),
            pl.col("stations_per_geo_day").fill_null(1.0),
            pl.when(pl.col("geo_active_days").fill_null(0) > 0)
            .then(
                pl.col("top1_days").fill_null(0).cast(pl.Float64)
                / pl.col("geo_active_days").cast(pl.Float64)
            )
            .otherwise(1.0)
            .alias("anchor_day_return_rate"),
            pl.col("top1_station_share").fill_null(1.0),
            pl.col("top2_station_share").fill_null(1.0),
            pl.col("norm_station_entropy").fill_null(0.0),
            pl.col("top1_top2_distance_km").fill_null(0.0),
            pl.col("rog2_km").fill_null(0.0),
            pl.col("work_offwork_km").cast(pl.Float64),
            pl.when(pl.col("unique_stations").fill_null(0) > 1)
            .then(pl.col("radius_of_gyration_km").fill_null(0.0))
            .otherwise(0.0)
            .alias("radius_of_gyration_km"),
            pl.col("any_switch_rate").fill_null(0.0),
            pl.col("active_handover_rate").fill_null(0.0),
            pl.col("active_handover_km").fill_null(0.0),
            (
                pl.col("n_episodes").cast(pl.Float64)
                / pl.col("active_days").cast(pl.Float64)
            ).alias("episodes_per_active_day"),
            (
                pl.col("total_online_sec")
                / pl.col("active_days").cast(pl.Float64)
                / 60.0
            ).alias("online_min_per_active_day"),
        )
        .with_columns(
            pl.when(pl.col("radius_of_gyration_km") > 1e-6)
            .then((pl.col("rog2_km") / pl.col("radius_of_gyration_km")).clip(0.0, 1.0))
            .otherwise(1.0)
            .alias("returner_index"),
            (
                pl.col("n_active_handovers").cast(pl.Float64)
                / pl.when(pl.col("geo_online_hours") > (1.0 / 60.0))
                .then(pl.col("geo_online_hours"))
                .otherwise(1.0 / 60.0)
            ).alias("handovers_per_online_hour"),
        )
        .select(list(USER_FEATURE_SCHEMA.keys()))
        .sort("user_id")
    )


def fit_empirical_bayes_priors(
    train_features: pl.DataFrame,
    *,
    min_geo_events: int = 5,
) -> dict[str, float]:
    """Оценивает априорные средние долей и темпа хэндоверов на Train."""
    reliable = train_features.filter(pl.col("geo_events") >= min_geo_events)
    if reliable.is_empty():
        reliable = train_features.filter(pl.col("geo_events") >= 1)
    source = reliable if not reliable.is_empty() else train_features
    if source.is_empty():
        return {
            **{col: 0.0 for col, _, _ in SHARE_SPECS},
            HO_PRIOR_KEY: 0.0,
        }
    priors = {
        col: float(source[col].mean())  # type: ignore[arg-type]
        for col, _, _ in SHARE_SPECS
    }
    tot_geo_h = float(source["geo_online_hours"].sum())
    priors[HO_PRIOR_KEY] = (
        float(source["n_active_handovers"].sum()) / tot_geo_h if tot_geo_h > 0 else 0.0
    )
    return priors


def apply_empirical_bayes_smoothing(
    features: pl.DataFrame,
    priors: dict[str, float],
) -> pl.DataFrame:
    """Сжимает выборочные доли и темп хэндоверов к априорным оценкам Train."""
    if features.is_empty():
        return features.clone()
    exprs = [
        (
            (pl.col(cnt_col).cast(pl.Float64) * pl.col(col) + alpha * priors[col])
            / (pl.col(cnt_col).cast(pl.Float64) + alpha)
        ).alias(col)
        for col, cnt_col, alpha in SHARE_SPECS
        if col in priors
    ]
    if HO_PRIOR_KEY in priors:
        exprs.append(
            (
                (
                    pl.col("n_active_handovers").cast(pl.Float64)
                    + HO_PRIOR_EXPOSURE_HOURS * priors[HO_PRIOR_KEY]
                )
                / (pl.col("geo_online_hours") + HO_PRIOR_EXPOSURE_HOURS)
            ).alias("handovers_per_online_hour")
        )
    return features.with_columns(exprs)
