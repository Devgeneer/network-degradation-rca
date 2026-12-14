"""Раннее оповещение (Early Warning) и каузальный контекст соседей для Issue #10.

Правила сигналов используют ТОЛЬКО онлайн-доступные поля `ONLINE_SIGNAL_COLUMNS`
и никогда не читают целевые/ретроспективные колонки `EVALUATION_COLUMNS`.
Эталонные метки для оценки — формально определённые правила наблюдаемой тишины
(не подтверждённые журналы отказов оборудования).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, cast

import numpy as np
import polars as pl
from sklearn.neighbors import BallTree

from telecom_ml.tasks.downtime import ActivityMatrices
from telecom_ml.tasks.downtime_model import EVALUATION_COLUMNS, KEY_COLUMNS

EARTH_RADIUS_KM = 6371.0

ONLINE_SIGNAL_COLUMNS: tuple[str, ...] = (
    "episode_id",
    "station_id",
    "station_group",
    "silence_start",
    "prediction_time",
    "elapsed_min",
    "predicted_remaining_min",
    "B0",
    "B1",
    "B2",
    "threshold_p90",
    "threshold_p95",
    "anomaly_p90",
    "anomaly_p95",
)

SUPPORTED_RULES: tuple[str, ...] = (
    "km_reactive",
    "b2_early",
    "catboost_early",
    "b2_two_tier",
    "catboost_two_tier",
)


def _assert_online_only(frame: pl.DataFrame) -> None:
    forbidden = set(frame.columns) & set(EVALUATION_COLUMNS)
    if forbidden:
        cols = sorted(forbidden)
        raise ValueError(f"Целевые/ретроспективные колонки запрещены в сигнале: {cols}")
    missing = set(ONLINE_SIGNAL_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(
            f"В онлайн-таблице отсутствуют обязательные колонки: {sorted(missing)}"
        )


def score_online_warnings(
    online_frame: pl.DataFrame,
    *,
    rule: str = "catboost_two_tier",
    min_early_age_min: int = 30,
    min_prolonged_min: int = 120,
) -> pl.DataFrame:
    """Вычисляет каузальный сигнал на каждом прогнозном объекте строго без целей.

    Возвращает таблицу с ключами `KEY_COLUMNS` и колонками:
    - `watch_trigger`: превентивное превышение прогнозной длительностью KM P95;
    - `alert_trigger`: подтверждённое превышение фактическим возрастом KM P90;
    - `signal_level`: `"none"` / `"watch"` / `"alert"`;
    - `is_signal`: булев флаг выдачи сигнала по выбранному правилу `rule`.
    """
    if rule not in SUPPORTED_RULES:
        raise ValueError(
            f"Неизвестное правило {rule!r}; допустимы: {list(SUPPORTED_RULES)}"
        )
    if min_early_age_min < 15 or min_prolonged_min < min_early_age_min:
        raise ValueError("Некорректные минимальные горизонты правила сигнала")
    _assert_online_only(online_frame)

    if online_frame.is_empty():
        return online_frame.select(KEY_COLUMNS).with_columns(
            pl.lit(False, dtype=pl.Boolean).alias("watch_trigger"),
            pl.lit(False, dtype=pl.Boolean).alias("alert_trigger"),
            pl.lit("none", dtype=pl.String).alias("signal_level"),
            pl.lit(False, dtype=pl.Boolean).alias("is_signal"),
        )

    km_alert = pl.col("anomaly_p90").fill_null(False) & (
        pl.col("elapsed_min") >= min_prolonged_min
    )
    cb_total = pl.col("elapsed_min") + pl.col("predicted_remaining_min")
    b2_total = pl.col("elapsed_min") + pl.col("B2")
    cb_watch = (
        (pl.col("elapsed_min") >= min_early_age_min)
        & pl.col("threshold_p95").is_not_null()
        & (cb_total > pl.col("threshold_p95"))
        & (cb_total >= min_prolonged_min)
    ).fill_null(False)
    b2_watch = (
        (pl.col("elapsed_min") >= min_early_age_min)
        & pl.col("threshold_p95").is_not_null()
        & (b2_total > pl.col("threshold_p95"))
        & (b2_total >= min_prolonged_min)
    ).fill_null(False)

    if rule == "km_reactive":
        watch_expr = pl.lit(False)
        alert_expr = km_alert
    elif rule == "b2_early":
        watch_expr = b2_watch
        alert_expr = pl.lit(False)
    elif rule == "catboost_early":
        watch_expr = cb_watch
        alert_expr = pl.lit(False)
    elif rule == "b2_two_tier":
        watch_expr = b2_watch
        alert_expr = km_alert
    else:
        # catboost_two_tier
        watch_expr = cb_watch
        alert_expr = km_alert

    return (
        online_frame.select(
            *KEY_COLUMNS,
            watch_expr.alias("watch_trigger"),
            alert_expr.alias("alert_trigger"),
        )
        .with_columns(
            pl.when(pl.col("alert_trigger"))
            .then(pl.lit("alert"))
            .when(pl.col("watch_trigger"))
            .then(pl.lit("watch"))
            .otherwise(pl.lit("none"))
            .alias("signal_level")
        )
        .with_columns((pl.col("signal_level") != "none").alias("is_signal"))
    )


def deduplicate_episode_signals(
    online_frame: pl.DataFrame,
    row_signals: pl.DataFrame,
) -> pl.DataFrame:
    """Схлопывает построчные срабатывания до первого сигнала на эпизод тишины."""
    _assert_online_only(online_frame)
    joined = online_frame.join(
        row_signals.select(
            *KEY_COLUMNS, "watch_trigger", "alert_trigger", "signal_level", "is_signal"
        ),
        on=list(KEY_COLUMNS),
        how="left",
        validate="1:1",
        maintain_order="left",
    ).sort(["episode_id", "prediction_time"])

    return (
        joined.group_by("episode_id", maintain_order=True)
        .agg(
            pl.col("station_id").first(),
            pl.col("station_group").first(),
            pl.col("silence_start").first(),
            pl.col("threshold_p90").first(),
            pl.col("threshold_p95").first(),
            pl.col("is_signal").any().alias("alerted"),
            pl.col("alert_trigger").any().alias("reached_confirmed_alert"),
            pl.col("is_signal").sum().cast(pl.UInt32).alias("n_signal_ticks"),
            pl.col("prediction_time")
            .filter(pl.col("is_signal"))
            .first()
            .alias("first_signal_time"),
            pl.col("elapsed_min")
            .filter(pl.col("is_signal"))
            .first()
            .alias("first_signal_elapsed_min"),
            pl.col("signal_level")
            .filter(pl.col("is_signal"))
            .first()
            .alias("first_signal_level"),
            pl.col("predicted_remaining_min")
            .filter(pl.col("is_signal"))
            .first()
            .alias("predicted_remaining_at_signal"),
            pl.col("B2").filter(pl.col("is_signal")).first().alias("b2_at_signal"),
        )
        .with_columns(
            pl.col("first_signal_level").fill_null("none"),
            (
                pl.col("alerted")
                & pl.col("threshold_p90").is_not_null()
                & (pl.col("first_signal_elapsed_min") <= pl.col("threshold_p90"))
            ).alias("signaled_before_p90"),
        )
    )


def build_episode_ground_truth(
    predictions_with_eval: pl.DataFrame,
    *,
    min_prolonged_min: int = 120,
) -> pl.DataFrame:
    """Ретроспективная разметка эпизодов по явному правилу (НЕ журнал аварий).

    Эталон `is_anomalous_prolonged`:
    - `True`, если фактическая наблюдаемая длительность эпизода строго больше
      индивидуального порога `threshold_p90` И не меньше `min_prolonged_min`
      (подтверждено даже при правом цензурировании после пробоя порога);
    - `False`, если эпизод полностью завершён внутри сплита (`ep_complete`) и
      не превысил критерий;
    - `null`, если эпизод цензурирован справа до достижения критерия.
    """
    return (
        predictions_with_eval.group_by("episode_id")
        .agg(
            pl.col("station_id").first(),
            pl.col("station_group").first(),
            pl.col("silence_start").first(),
            pl.col("observed_end").max().alias("ep_observed_end"),
            pl.col("regression_target_known").all().alias("ep_complete"),
            pl.col("evaluation_affected").any().alias("ep_evaluation_affected"),
            pl.col("threshold_p90").first().alias("gt_threshold_p90"),
        )
        .with_columns(
            (
                (pl.col("ep_observed_end") - pl.col("silence_start")).dt.total_seconds()
                / 60.0
            ).alias("ep_observed_duration_min")
        )
        .with_columns(
            pl.when(
                pl.col("gt_threshold_p90").is_not_null()
                & (pl.col("ep_observed_duration_min") > pl.col("gt_threshold_p90"))
                & (pl.col("ep_observed_duration_min") >= float(min_prolonged_min))
            )
            .then(pl.lit(True))
            .when(pl.col("ep_complete") & pl.col("gt_threshold_p90").is_not_null())
            .then(pl.lit(False))
            .otherwise(None)
            .alias("is_anomalous_prolonged")
        )
        .drop("gt_threshold_p90")
    )


def evaluate_episode_warnings(
    episode_signals: pl.DataFrame,
    episode_gt: pl.DataFrame,
    *,
    period_days: float,
) -> dict[str, float | int | None]:
    """Считает точность, полноту, F1, частоту сигналов и упреждение на эпизодах."""
    if period_days <= 0:
        raise ValueError("period_days должен быть положительным")
    joined = episode_gt.join(
        episode_signals.select(
            "episode_id",
            "alerted",
            "reached_confirmed_alert",
            "first_signal_time",
            "first_signal_elapsed_min",
            "first_signal_level",
            "signaled_before_p90",
            "threshold_p90",
        ),
        on="episode_id",
        how="left",
        validate="1:1",
    ).with_columns(pl.col("alerted").fill_null(False))

    n_total = joined.height
    n_alerts_all = int(joined["alerted"].sum())
    known = joined.filter(pl.col("is_anomalous_prolonged").is_not_null())
    n_known = known.height
    n_unknown = n_total - n_known
    if n_known == 0:
        return {
            "n_episodes": n_total,
            "n_known_episodes": 0,
            "n_unknown_episodes": n_unknown,
            "n_positive": 0,
            "n_alerts_all": n_alerts_all,
            "n_alerts_known": 0,
            "alert_rate_all": n_alerts_all / n_total if n_total else 0.0,
            "alerts_per_day": n_alerts_all / period_days,
            "precision": None,
            "recall": None,
            "f1": None,
            "early_before_p90_share": None,
            "median_first_alert_age_min": None,
            "median_advance_before_p90_min": None,
            "median_lead_to_end_min": None,
        }

    tp = int((known["alerted"] & known["is_anomalous_prolonged"]).sum())
    fp = int((known["alerted"] & (~known["is_anomalous_prolonged"])).sum())
    fn = int(((~known["alerted"]) & known["is_anomalous_prolonged"]).sum())
    n_pos = tp + fn
    n_al_known = tp + fp
    precision = float(tp / n_al_known) if n_al_known > 0 else None
    recall = float(tp / n_pos) if n_pos > 0 else None
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision is not None and recall is not None and (precision + recall) > 0)
        else 0.0
    )

    tp_df = known.filter(pl.col("alerted") & pl.col("is_anomalous_prolonged"))
    if tp_df.is_empty():
        early_share = None
        med_age = None
        med_adv = None
        med_lead = None
    else:
        early_share = float(cast(float, tp_df["signaled_before_p90"].mean()))
        med_age = float(cast(float, tp_df["first_signal_elapsed_min"].median()))
        early_tp = tp_df.filter(pl.col("signaled_before_p90"))
        med_adv = (
            float(
                cast(
                    float,
                    (
                        early_tp["threshold_p90"] - early_tp["first_signal_elapsed_min"]
                    ).median(),
                )
            )
            if not early_tp.is_empty()
            else 0.0
        )
        lead_series = (
            tp_df["ep_observed_end"] - tp_df["first_signal_time"]
        ).dt.total_seconds() / 60.0
        med_lead = float(cast(float, lead_series.median()))

    return {
        "n_episodes": n_total,
        "n_known_episodes": n_known,
        "n_unknown_episodes": n_unknown,
        "n_positive": n_pos,
        "n_alerts_all": n_alerts_all,
        "n_alerts_known": n_al_known,
        "alert_rate_all": float(n_alerts_all / n_total) if n_total else 0.0,
        "alerts_per_day": float(n_alerts_all / period_days),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "early_before_p90_share": early_share,
        "median_first_alert_age_min": med_age,
        "median_advance_before_p90_min": med_adv,
        "median_lead_to_end_min": med_lead,
    }


def evaluate_continues_120(
    frame: pl.DataFrame,
    prediction_col: str,
    *,
    threshold_min: float = 120.0,
) -> dict[str, float | int | None]:
    """Объектная оценка прогноза продолжения тишины `continues_120_min`."""
    known = frame.filter(
        pl.col("continues_120_known")
        & pl.col("continues_120_min").is_not_null()
        & pl.col(prediction_col).is_not_null()
    )
    if known.is_empty():
        return {
            "n": 0,
            "alert_rate": 0.0,
            "precision": None,
            "recall": None,
            "f1": None,
        }
    al = known[prediction_col] >= threshold_min
    y = known["continues_120_min"]
    tp = int((al & y).sum())
    fp = int((al & (~y)).sum())
    fn = int(((~al) & y).sum())
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else None
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    f1 = (
        float(2.0 * prec * rec / (prec + rec))
        if (prec is not None and rec is not None and (prec + rec) > 0)
        else 0.0
    )
    return {
        "n": known.height,
        "alert_rate": float((tp + fp) / known.height),
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }


def build_valid_neighbor_map(
    stations: pl.DataFrame,
    *,
    k_neighbors: int = 5,
) -> dict[int, tuple[list[int], float]]:
    """Строит карту k ближайших валидных БС Шанхая (исключая -1 и 33 вне границ).

    Восстановленные координаты (`imputed_lat`/`imputed_lon`) НЕ используются.
    Возвращает `{station_id: (neighbor_ids, mean_distance_km)}`.
    """
    valid = stations.filter(
        (pl.col("station_id") >= 0) & pl.col("is_valid_shanghai_coord")
    ).sort("station_id")
    st_ids = valid["station_id"].to_numpy().astype(np.int64)
    if len(st_ids) < 2:
        return {}
    lats = valid["latitude"].to_numpy().astype(np.float64)
    lons = valid["longitude"].to_numpy().astype(np.float64)
    coords_rad = np.radians(np.column_stack([lats, lons]))
    k_query = min(k_neighbors + 1, len(st_ids))
    tree = BallTree(coords_rad, metric="haversine")
    dists_rad, idxs = tree.query(coords_rad, k=k_query)
    out: dict[int, tuple[list[int], float]] = {}
    for row_i, sid in enumerate(st_ids.tolist()):
        nb_ids = [int(st_ids[int(j)]) for j in idxs[row_i, 1:]]
        mean_km = float(np.mean(dists_rad[row_i, 1:]) * EARTH_RADIUS_KM)
        out[int(sid)] = (nb_ids, mean_km)
    return out


def attach_neighbor_context(
    episode_signals: pl.DataFrame,
    matrices: ActivityMatrices,
    origin: datetime,
    warmup_end: datetime,
    neighbor_map: dict[int, tuple[list[int], float]],
    *,
    minutes: int = 15,
) -> pl.DataFrame:
    """Добавляет строго каузальный контекст соседних БС на момент `first_signal_time`.

    Для каждого сработавшего эпизода используются ТОЛЬКО завершённые окна строго
    до `first_signal_time` (`[silence_start, first_signal_time)`) и июньская база
    `[origin, warmup_end)`. Причины формулируются строго как гипотезы.
    """
    if episode_signals.is_empty():
        return episode_signals.with_columns(
            pl.lit(None, dtype=pl.String).alias("neighbor_context_status"),
            pl.lit(None, dtype=pl.Float64).alias("neighbor_mean_dist_km"),
            pl.lit(None, dtype=pl.Float64).alias("neighbor_active_share"),
            pl.lit(None, dtype=pl.Float64).alias("neighbor_warmup_active_share"),
            pl.lit(None, dtype=pl.Float64).alias("neighbor_activity_ratio"),
            pl.lit(None, dtype=pl.Int32).alias("neighbors_silent_count"),
            pl.lit(None, dtype=pl.Float64).alias("city_active_share_at_signal"),
            pl.lit(None, dtype=pl.Float64).alias("city_active_ratio_vs_hour"),
            pl.lit(None, dtype=pl.String).alias("context_hypothesis"),
        )

    step_sec = minutes * 60
    warm_bins = int((warmup_end - origin).total_seconds() // step_sec)
    n_st, n_bins = matrices.activity.shape
    if not 0 < warm_bins <= n_bins:
        raise ValueError("Неверная граница warmup_end относительно matrices")

    id_to_row = {int(s): idx for idx, s in enumerate(matrices.station_ids.tolist())}
    # Префиксные суммы по окнам для O(1) запросов по любому интервалу [b0, b1)
    prefix_act = np.zeros((n_st, n_bins + 1), dtype=np.int32)
    np.cumsum(matrices.activity, axis=1, dtype=np.int32, out=prefix_act[:, 1:])
    warmup_share_arr = prefix_act[:, warm_bins].astype(np.float64) / float(warm_bins)
    city_active_per_bin = matrices.activity.mean(axis=0)

    # Июньская почасовая норма активности по городу (чтобы не путать 04:00 со сбоем!)
    bins_per_hour = max(1, 60 // minutes)
    origin_hour = origin.hour
    warm_hours = ((np.arange(warm_bins) // bins_per_hour) + origin_hour) % 24
    city_global_warm = float(np.mean(city_active_per_bin[:warm_bins]))
    city_hour_base = np.full(24, max(city_global_warm, 0.01), dtype=np.float64)
    for hr in range(24):
        m_hr = warm_hours == hr
        if np.any(m_hr):
            city_hour_base[hr] = max(
                float(np.mean(city_active_per_bin[:warm_bins][m_hr])), 0.01
            )

    statuses: list[str] = []
    mean_dists: list[float | None] = []
    nb_shares: list[float | None] = []
    nb_warm: list[float | None] = []
    nb_ratios: list[float | None] = []
    nb_silent: list[int | None] = []
    city_shares: list[float | None] = []
    city_ratios: list[float | None] = []
    hypotheses: list[str] = []

    for row in episode_signals.select(
        "station_id", "silence_start", "alerted", "first_signal_time"
    ).iter_rows(named=True):
        if not row["alerted"] or row["first_signal_time"] is None:
            statuses.append("no_signal")
            mean_dists.append(None)
            nb_shares.append(None)
            nb_warm.append(None)
            nb_ratios.append(None)
            nb_silent.append(None)
            city_shares.append(None)
            city_ratios.append(None)
            hypotheses.append("no_signal")
            continue

        sid = int(row["station_id"])
        sig_dt = cast(datetime, row["first_signal_time"])
        sil_dt = cast(datetime, row["silence_start"])
        b_end = int((sig_dt - origin).total_seconds() // step_sec)
        b_start = int((sil_dt - origin).total_seconds() // step_sec)
        b_end = max(1, min(b_end, n_bins))
        b_start = max(0, min(b_start, b_end - 1))
        width = float(b_end - b_start)

        last_bin = b_end - 1
        city_sh = float(city_active_per_bin[last_bin])
        last_hr = int(((last_bin // bins_per_hour) + origin_hour) % 24)
        city_rat = float(city_sh / city_hour_base[last_hr])
        city_shares.append(city_sh)
        city_ratios.append(city_rat)
        is_citywide_drop = city_rat < 0.30

        nb_info = neighbor_map.get(sid)
        if nb_info is None:
            statuses.append("invalid_station_coord")
            mean_dists.append(None)
            nb_shares.append(None)
            nb_warm.append(None)
            nb_ratios.append(None)
            nb_silent.append(None)
            hypotheses.append(
                "collection_or_citywide_drop_hypothesis"
                if is_citywide_drop
                else "no_spatial_context_invalid_coord"
            )
            continue

        nb_ids, mean_km = nb_info
        nb_rows = [id_to_row[nb] for nb in nb_ids if nb in id_to_row]
        if not nb_rows:
            statuses.append("neighbors_unavailable")
            mean_dists.append(mean_km)
            nb_shares.append(None)
            nb_warm.append(None)
            nb_ratios.append(None)
            nb_silent.append(None)
            hypotheses.append("mixed_local_context_hypothesis")
            continue

        idx_arr = np.array(nb_rows, dtype=np.int64)
        active_counts = prefix_act[idx_arr, b_end] - prefix_act[idx_arr, b_start]
        cur_share = float(np.mean(active_counts / width))
        base_share = float(np.mean(warmup_share_arr[idx_arr]))
        ratio = float(cur_share / max(base_share, 0.01))
        n_sil = int(np.sum(active_counts == 0))

        statuses.append("ok")
        mean_dists.append(mean_km)
        nb_shares.append(cur_share)
        nb_warm.append(base_share)
        nb_ratios.append(ratio)
        nb_silent.append(n_sil)

        if is_citywide_drop:
            hypotheses.append("collection_or_citywide_drop_hypothesis")
        elif ratio >= 0.80 and n_sil <= 1:
            hypotheses.append("local_silence_neighbors_active_hypothesis")
        elif ratio < 0.50 or n_sil >= max(3, (len(nb_rows) + 1) // 2):
            hypotheses.append("area_wide_lull_or_night_hypothesis")
        else:
            hypotheses.append("mixed_local_context_hypothesis")

    return episode_signals.with_columns(
        pl.Series("neighbor_context_status", statuses, dtype=pl.String),
        pl.Series("neighbor_mean_dist_km", mean_dists, dtype=pl.Float64),
        pl.Series("neighbor_active_share", nb_shares, dtype=pl.Float64),
        pl.Series("neighbor_warmup_active_share", nb_warm, dtype=pl.Float64),
        pl.Series("neighbor_activity_ratio", nb_ratios, dtype=pl.Float64),
        pl.Series("neighbors_silent_count", nb_silent, dtype=pl.Int32),
        pl.Series("city_active_share_at_signal", city_shares, dtype=pl.Float64),
        pl.Series("city_active_ratio_vs_hour", city_ratios, dtype=pl.Float64),
        pl.Series("context_hypothesis", hypotheses, dtype=pl.String),
    )


def summarize_regression_and_warnings(
    frame: pl.DataFrame,
    *,
    rule: str = "catboost_two_tier",
    min_early_age_min: int = 30,
    min_prolonged_min: int = 120,
) -> dict[str, Any]:
    """Считает согласованную сводку по `continues_120_min` и эпизодам для сплита."""
    online = frame.select(list(ONLINE_SIGNAL_COLUMNS))
    row_sig = score_online_warnings(
        online,
        rule=rule,
        min_early_age_min=min_early_age_min,
        min_prolonged_min=min_prolonged_min,
    )
    ep_sig = deduplicate_episode_signals(online, row_sig)
    ep_gt = build_episode_ground_truth(frame, min_prolonged_min=min_prolonged_min)
    t_min = cast(datetime, frame["prediction_time"].min())
    t_max = cast(datetime, frame["prediction_time"].max())
    period_days = max((t_max - t_min).total_seconds() / 86400.0, 1.0 / 96.0)
    return {
        "episode_signals": ep_sig,
        "episode_gt": ep_gt,
        "episode_metrics": evaluate_episode_warnings(
            ep_sig, ep_gt, period_days=period_days
        ),
        "continues_120_catboost": evaluate_continues_120(
            frame, "predicted_remaining_min", threshold_min=float(min_prolonged_min)
        ),
        "continues_120_b2": evaluate_continues_120(
            frame, "B2", threshold_min=float(min_prolonged_min)
        ),
    }
