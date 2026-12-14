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
    "source_p90",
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
    # Превентивный watch строго ограничен ДО подтверждения km_alert,
    # чтобы прогностические правила не получали автоматические попадания постфактум.
    pre_confirm = ~km_alert
    cb_total = pl.col("elapsed_min") + pl.col("predicted_remaining_min")
    b2_total = pl.col("elapsed_min") + pl.col("B2")
    cb_watch = (
        pre_confirm
        & (pl.col("elapsed_min") >= min_early_age_min)
        & pl.col("threshold_p95").is_not_null()
        & (cb_total > pl.col("threshold_p95"))
        & (cb_total >= min_prolonged_min)
    ).fill_null(False)
    b2_watch = (
        pre_confirm
        & (pl.col("elapsed_min") >= min_early_age_min)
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
    *,
    prior_alerted_episodes: set[str] | frozenset[str] | None = None,
    split_start: datetime | None = None,
) -> pl.DataFrame:
    """Схлопывает построчные срабатывания до первого сигнала на эпизод тишины.

    Если передано множество `prior_alerted_episodes` (эпизоды, уже выдавшие сигнал
    в предыдущем сплите), повторный «первый» сигнал в новом сплите подавляется
    (`alerted == False`, `suppressed_prior_split == True`).
    """
    _assert_online_only(online_frame)
    prior_list = sorted(prior_alerted_episodes) if prior_alerted_episodes else []
    joined = (
        online_frame.join(
            row_signals.select(
                *KEY_COLUMNS,
                "watch_trigger",
                "alert_trigger",
                "signal_level",
                "is_signal",
            ),
            on=list(KEY_COLUMNS),
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        .with_columns(
            pl.col("episode_id").is_in(prior_list).alias("_prior_alerted"),
        )
        .with_columns(
            (pl.col("is_signal") & (~pl.col("_prior_alerted"))).alias("_eff_signal"),
        )
        .sort(["episode_id", "prediction_time"])
    )

    carried_expr = (
        (pl.col("silence_start") < pl.lit(split_start))
        if split_start is not None
        else pl.lit(False)
    )

    return (
        joined.group_by("episode_id", maintain_order=True)
        .agg(
            pl.col("station_id").first(),
            pl.col("station_group").first(),
            pl.col("silence_start").first(),
            pl.col("threshold_p90").first(),
            pl.col("threshold_p95").first(),
            pl.col("source_p90").first().alias("threshold_p90_source"),
            pl.col("_prior_alerted").first().alias("already_alerted_prior_split"),
            (pl.col("_prior_alerted") & pl.col("is_signal"))
            .any()
            .alias("suppressed_prior_split"),
            pl.col("_eff_signal").any().alias("alerted"),
            (pl.col("alert_trigger") & (~pl.col("_prior_alerted")))
            .any()
            .alias("reached_confirmed_alert"),
            pl.col("_eff_signal").sum().cast(pl.UInt32).alias("n_signal_ticks"),
            pl.col("prediction_time")
            .filter(pl.col("_eff_signal"))
            .first()
            .alias("first_signal_time"),
            pl.col("elapsed_min")
            .filter(pl.col("_eff_signal"))
            .first()
            .alias("first_signal_elapsed_min"),
            pl.col("signal_level")
            .filter(pl.col("_eff_signal"))
            .first()
            .alias("first_signal_level"),
            pl.col("predicted_remaining_min")
            .filter(pl.col("_eff_signal"))
            .first()
            .alias("predicted_remaining_at_signal"),
            pl.col("B2").filter(pl.col("_eff_signal")).first().alias("b2_at_signal"),
        )
        .with_columns(
            pl.col("first_signal_level").fill_null("none"),
            carried_expr.alias("is_carried_over"),
            (
                pl.col("alerted")
                & (pl.col("first_signal_level") == "watch")
                & pl.col("threshold_p90").is_not_null()
                & (pl.col("first_signal_elapsed_min") <= pl.col("threshold_p90"))
            ).alias("signaled_before_p90"),
            (
                pl.col("alerted")
                & (pl.col("first_signal_level") == "watch")
                & pl.col("threshold_p90").is_not_null()
                & (pl.col("first_signal_elapsed_min") < pl.col("threshold_p90"))
            ).alias("signaled_strictly_before_p90"),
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
    """Считает раздельно превентивные (`watch`) и общие 2-tier метрики на эпизодах.

    Важно:
    - Для реактивного уровня `alert` (`anomaly_p90 & elapsed >= 120`) точность на
      известных эпизодах равна `1.0` по определению эталона; реальная прогностическая
      точность измеряется отдельно в `watch_precision` / `watch_early_recall`.
    - `median_lead_to_end_complete_min` считается СТРОГО на завершённых TP
      (`ep_complete == True`); правоцензурированные TP выносятся отдельно как
      нижняя граница (`median_lead_lower_bound_censored_min`).
    """
    if period_days <= 0:
        raise ValueError("period_days должен быть положительным")
    sig_cols = [
        "episode_id",
        "alerted",
        "reached_confirmed_alert",
        "first_signal_time",
        "first_signal_elapsed_min",
        "first_signal_level",
        "signaled_before_p90",
        "signaled_strictly_before_p90",
        "threshold_p90",
    ]
    has_prior_col = "already_alerted_prior_split" in episode_signals.columns
    if has_prior_col:
        sig_cols.append("already_alerted_prior_split")
    joined = episode_gt.join(
        episode_signals.select(sig_cols),
        on="episode_id",
        how="left",
        validate="1:1",
    ).with_columns(
        pl.col("alerted").fill_null(False),
        pl.col("first_signal_level").fill_null("none"),
        pl.col("signaled_before_p90").fill_null(False),
        pl.col("signaled_strictly_before_p90").fill_null(False),
        (
            pl.col("already_alerted_prior_split").fill_null(False)
            if has_prior_col
            else pl.lit(False)
        ).alias("_prior_excl"),
    )

    n_total = joined.height
    n_prior_excl = int(joined["_prior_excl"].sum())
    n_alerts_all = int(joined["alerted"].sum())
    # Эпизоды, уже выдавшие сигнал в прошлом сплите, не являются кандидатами
    # на новый первый сигнал и не должны считаться False Negatives.
    at_risk = joined.filter(~pl.col("_prior_excl"))
    known = at_risk.filter(pl.col("is_anomalous_prolonged").is_not_null())
    n_known = known.height
    n_unknown = at_risk.height - n_known
    if n_known == 0:
        return {
            "n_episodes": n_total,
            "n_prior_alerted_excluded": n_prior_excl,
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
            "watch_n_alerts_known": 0,
            "watch_precision": None,
            "watch_early_recall": None,
            "watch_strictly_before_p90_recall": None,
            "watch_f1": None,
            "early_tp_conditional_share": None,
            "median_first_alert_age_min": None,
            "median_advance_before_p90_min": None,
            "median_lead_to_end_complete_min": None,
            "n_tp_complete": 0,
            "n_tp_right_censored": 0,
            "median_lead_lower_bound_censored_min": None,
        }

    is_pos = known["is_anomalous_prolonged"]
    tp = int((known["alerted"] & is_pos).sum())
    fp = int((known["alerted"] & (~is_pos)).sum())
    fn = int(((~known["alerted"]) & is_pos).sum())
    n_pos = tp + fn
    n_al_known = tp + fp
    precision = float(tp / n_al_known) if n_al_known > 0 else None
    recall = float(tp / n_pos) if n_pos > 0 else None
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision is not None and recall is not None and (precision + recall) > 0)
        else 0.0
    )

    # Строго превентивные метрики (первый сигнал — watch ДО подтверждения)
    is_watch_first = known["alerted"] & (known["first_signal_level"] == "watch")
    tp_watch = int((is_watch_first & is_pos).sum())
    fp_watch = int((is_watch_first & (~is_pos)).sum())
    n_watch_known = tp_watch + fp_watch
    tp_strict_before = int(
        (known["alerted"] & known["signaled_strictly_before_p90"] & is_pos).sum()
    )
    watch_precision = float(tp_watch / n_watch_known) if n_watch_known > 0 else None
    watch_early_recall = float(tp_watch / n_pos) if n_pos > 0 else None
    watch_strict_recall = float(tp_strict_before / n_pos) if n_pos > 0 else None
    watch_f1 = (
        float(
            2.0
            * watch_precision
            * watch_early_recall
            / (watch_precision + watch_early_recall)
        )
        if (
            watch_precision is not None
            and watch_early_recall is not None
            and (watch_precision + watch_early_recall) > 0
        )
        else (0.0 if n_pos > 0 else None)
    )

    tp_df = known.filter(pl.col("alerted") & pl.col("is_anomalous_prolonged"))
    if tp_df.is_empty():
        early_cond_share = None
        med_age = None
        med_adv = None
        med_lead_complete = None
        n_tp_complete = 0
        n_tp_censored = 0
        med_lead_censored = None
    else:
        early_cond_share = float(cast(float, tp_df["signaled_before_p90"].mean()))
        med_age = float(cast(float, tp_df["first_signal_elapsed_min"].median()))
        strict_early_tp = tp_df.filter(pl.col("signaled_before_p90"))
        med_adv = (
            float(
                cast(
                    float,
                    (
                        strict_early_tp["threshold_p90"]
                        - strict_early_tp["first_signal_elapsed_min"]
                    ).median(),
                )
            )
            if not strict_early_tp.is_empty()
            else 0.0
        )
        tp_comp = tp_df.filter(pl.col("ep_complete"))
        tp_cens = tp_df.filter(~pl.col("ep_complete"))
        n_tp_complete = tp_comp.height
        n_tp_censored = tp_cens.height
        med_lead_complete = (
            float(
                cast(
                    float,
                    (
                        (
                            tp_comp["ep_observed_end"] - tp_comp["first_signal_time"]
                        ).dt.total_seconds()
                        / 60.0
                    ).median(),
                )
            )
            if n_tp_complete > 0
            else None
        )
        med_lead_censored = (
            float(
                cast(
                    float,
                    (
                        (
                            tp_cens["ep_observed_end"] - tp_cens["first_signal_time"]
                        ).dt.total_seconds()
                        / 60.0
                    ).median(),
                )
            )
            if n_tp_censored > 0
            else None
        )

    return {
        "n_episodes": n_total,
        "n_prior_alerted_excluded": n_prior_excl,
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
        "watch_n_alerts_known": n_watch_known,
        "watch_precision": watch_precision,
        "watch_early_recall": watch_early_recall,
        "watch_strictly_before_p90_recall": watch_strict_recall,
        "watch_f1": watch_f1,
        "early_tp_conditional_share": early_cond_share,
        "median_first_alert_age_min": med_age,
        "median_advance_before_p90_min": med_adv,
        "median_lead_to_end_complete_min": med_lead_complete,
        "n_tp_complete": n_tp_complete,
        "n_tp_right_censored": n_tp_censored,
        "median_lead_lower_bound_censored_min": med_lead_censored,
    }


def compare_paired_lead_time(
    signals_a: pl.DataFrame,
    signals_b: pl.DataFrame,
    episode_gt: pl.DataFrame,
) -> dict[str, float | int | None]:
    """Парное сравнение упреждения двух правил на ОБЩИХ истинных позитивах.

    Положительная разница `age_b - age_a` означает, что правило `a` сработало раньше.
    Дополнительно возвращает инкрементальные ранние (`watch`) TP и FP.
    """
    gt_k = episode_gt.filter(pl.col("is_anomalous_prolonged").is_not_null()).select(
        "episode_id", "is_anomalous_prolonged"
    )
    a = signals_a.select(
        "episode_id",
        pl.col("alerted").alias("a_al"),
        pl.col("first_signal_level").alias("a_lvl"),
        pl.col("first_signal_elapsed_min").alias("a_age"),
    )
    b = signals_b.select(
        "episode_id",
        pl.col("alerted").alias("b_al"),
        pl.col("first_signal_level").alias("b_lvl"),
        pl.col("first_signal_elapsed_min").alias("b_age"),
    )
    j = (
        gt_k.join(a, on="episode_id", how="left", validate="1:1")
        .join(b, on="episode_id", how="left", validate="1:1")
        .with_columns(
            pl.col("a_al").fill_null(False),
            pl.col("b_al").fill_null(False),
            pl.col("a_lvl").fill_null("none"),
            pl.col("b_lvl").fill_null("none"),
        )
    )
    shared_tp = j.filter(
        pl.col("is_anomalous_prolonged") & pl.col("a_al") & pl.col("b_al")
    )
    shared_watch_tp = shared_tp.filter(
        (pl.col("a_lvl") == "watch") & (pl.col("b_lvl") == "watch")
    )

    def _diff_stats(sub: pl.DataFrame) -> tuple[int, float | None, int, int, int]:
        if sub.is_empty():
            return 0, None, 0, 0, 0
        diff = sub["b_age"] - sub["a_age"]
        return (
            sub.height,
            float(cast(float, diff.median())),
            int((diff > 0).sum()),
            int((diff == 0).sum()),
            int((diff < 0).sum()),
        )

    n_sh, med_sh, a_win, tie, b_win = _diff_stats(shared_tp)
    n_sw, med_sw, aw_win, w_tie, bw_win = _diff_stats(shared_watch_tp)
    pos = j.filter(pl.col("is_anomalous_prolonged"))
    neg = j.filter(~pl.col("is_anomalous_prolonged"))
    a_watch_only_tp = int(((pos["a_lvl"] == "watch") & (pos["b_lvl"] != "watch")).sum())
    b_watch_only_tp = int(((pos["b_lvl"] == "watch") & (pos["a_lvl"] != "watch")).sum())
    a_only_fp = int((neg["a_al"] & (~neg["b_al"])).sum())
    b_only_fp = int((neg["b_al"] & (~neg["a_al"])).sum())

    return {
        "shared_tp_n": n_sh,
        "shared_tp_median_gain_a_min": med_sh,
        "shared_tp_a_earlier": a_win,
        "shared_tp_tied": tie,
        "shared_tp_b_earlier": b_win,
        "shared_watch_tp_n": n_sw,
        "shared_watch_tp_median_gain_a_min": med_sw,
        "shared_watch_tp_a_earlier": aw_win,
        "shared_watch_tp_tied": w_tie,
        "shared_watch_tp_b_earlier": bw_win,
        "a_only_watch_tp": a_watch_only_tp,
        "b_only_watch_tp": b_watch_only_tp,
        "a_only_fp": a_only_fp,
        "b_only_fp": b_only_fp,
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
        pairs = [
            (int(st_ids[int(j)]), float(dists_rad[row_i, pos]) * EARTH_RADIUS_KM)
            for pos, j in enumerate(idxs[row_i])
            if int(j) != row_i
        ][:k_neighbors]
        if not pairs:
            continue
        nb_ids = [p[0] for p in pairs]
        mean_km = float(np.mean([p[1] for p in pairs]))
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
    min_context_minutes: int = 120,
    max_context_minutes: int = 1440,
) -> pl.DataFrame:
    """Добавляет строго каузальный контекст соседних БС на момент `first_signal_time`.

    Гарантии:
    - Каждый сигнал обязан иметь `first_signal_time >= warmup_end`, `silence_start <=
      first_signal_time` и попадать внутрь `matrices` (иначе `ValueError`).
    - Каждый сосед и город нормируются к собственной июньской норме **для того же
      часа суток** (с учётом `origin.minute`), устраняя ночной перекос.
    - Окно контекста ограничено `[min_context_minutes, max_context_minutes]` строго
      до `first_signal_time` (`[ctx_start, b_end)`), исключая как шум 2-биновых окон,
      так и усреднение за месяцы на переходящих эпизодах.
    """
    if minutes <= 0 or 60 % minutes != 0:
        raise ValueError(f"minutes должен делить 60 без остатка, получено {minutes}")
    if min_context_minutes < minutes or max_context_minutes < min_context_minutes:
        raise ValueError("Некорректные границы min_context_minutes/max_context_minutes")
    if origin.tzinfo is not None or warmup_end.tzinfo is not None:
        raise ValueError("Ожидаются даты без часового пояса")

    step_sec = minutes * 60
    warm_sec = (warmup_end - origin).total_seconds()
    n_st, n_bins = matrices.activity.shape
    if warm_sec <= 0 or warm_sec % step_sec != 0:
        raise ValueError("warmup_end должен лежать на сетке minutes после origin")
    warm_bins = int(warm_sec // step_sec)
    if not 0 < warm_bins <= n_bins:
        raise ValueError("Неверная граница warmup_end относительно matrices")

    if episode_signals.is_empty():
        return episode_signals.with_columns(
            pl.lit(None, dtype=pl.String).alias("neighbor_context_status"),
            pl.lit(None, dtype=pl.Float64).alias("neighbor_mean_dist_km"),
            pl.lit(None, dtype=pl.Float64).alias("neighbor_active_share"),
            pl.lit(None, dtype=pl.Float64).alias("neighbor_expected_hour_share"),
            pl.lit(None, dtype=pl.Float64).alias("neighbor_activity_ratio"),
            pl.lit(None, dtype=pl.Int32).alias("neighbors_silent_count"),
            pl.lit(None, dtype=pl.Float64).alias("city_active_share_at_signal"),
            pl.lit(None, dtype=pl.Float64).alias("city_active_ratio_vs_hour"),
            pl.lit(None, dtype=pl.String).alias("context_hypothesis"),
        )

    id_to_row = {int(s): idx for idx, s in enumerate(matrices.station_ids.tolist())}
    prefix_act = np.zeros((n_st, n_bins + 1), dtype=np.int32)
    np.cumsum(matrices.activity, axis=1, dtype=np.int32, out=prefix_act[:, 1:])

    # Точный час суток для каждого бина (учитывает origin.minute!)
    origin_min = origin.hour * 60 + origin.minute
    bin_hours = ((origin_min + np.arange(n_bins, dtype=np.int64) * minutes) // 60) % 24
    warm_hours = bin_hours[:warm_bins]

    # Почасовые нормы по городу и по каждой станции в Warm-up
    city_active_per_bin = matrices.activity.mean(axis=0)
    city_global_warm = max(float(np.mean(city_active_per_bin[:warm_bins])), 0.01)
    city_hour_base = np.full(24, city_global_warm, dtype=np.float64)

    st_global_warm = prefix_act[:, warm_bins].astype(np.float64) / float(warm_bins)
    st_hour_base = np.repeat(st_global_warm[:, None], 24, axis=1)
    for hr in range(24):
        m_hr = warm_hours == hr
        if np.any(m_hr):
            city_hour_base[hr] = max(
                float(np.mean(city_active_per_bin[:warm_bins][m_hr])), 0.01
            )
            st_hour_base[:, hr] = matrices.activity[:, :warm_bins][:, m_hr].mean(axis=1)

    # Префиксные счётчики часов по оси бинов для O(1) расчёта ожидаемой доли в окне
    hour_counts_prefix = np.zeros((24, n_bins + 1), dtype=np.int32)
    for hr in range(24):
        np.cumsum((bin_hours == hr).astype(np.int32), out=hour_counts_prefix[hr, 1:])

    min_ctx_bins = max(1, min_context_minutes // minutes)
    max_ctx_bins = max(min_ctx_bins, max_context_minutes // minutes)

    statuses: list[str] = []
    mean_dists: list[float | None] = []
    nb_shares: list[float | None] = []
    nb_exp_shares: list[float | None] = []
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
            nb_exp_shares.append(None)
            nb_ratios.append(None)
            nb_silent.append(None)
            city_shares.append(None)
            city_ratios.append(None)
            hypotheses.append("no_signal")
            continue

        sid = int(row["station_id"])
        sig_dt = cast(datetime, row["first_signal_time"])
        sil_dt = cast(datetime, row["silence_start"])
        if sig_dt < warmup_end:
            raise ValueError(
                f"Сигнал {sig_dt!r} раньше конца Warm-up {warmup_end!r}: "
                "нарушение каузальности базы"
            )
        if sil_dt > sig_dt:
            raise ValueError(
                f"silence_start ({sil_dt!r}) позже first_signal_time ({sig_dt!r})"
            )
        end_sec = (sig_dt - origin).total_seconds()
        if end_sec <= 0 or end_sec > n_bins * step_sec:
            raise ValueError(
                f"first_signal_time ({sig_dt!r}) вне покрытия matrices "
                f"({n_bins} бинов от {origin!r})"
            )
        b_end = int(end_sec // step_sec)
        b_sil = max(0, int((sil_dt - origin).total_seconds() // step_sec))
        raw_len = max(b_end - b_sil, min_ctx_bins)
        ctx_len = min(raw_len, max_ctx_bins)
        ctx_start = max(0, b_end - ctx_len)
        width = float(b_end - ctx_start)

        last_bin = b_end - 1
        city_sh = float(city_active_per_bin[last_bin])
        last_hr = int(bin_hours[last_bin])
        city_rat = float(city_sh / city_hour_base[last_hr])
        city_shares.append(city_sh)
        city_ratios.append(city_rat)
        is_citywide_drop = city_rat < 0.30

        nb_info = neighbor_map.get(sid)
        if nb_info is None:
            statuses.append("invalid_station_coord")
            mean_dists.append(None)
            nb_shares.append(None)
            nb_exp_shares.append(None)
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
            nb_exp_shares.append(None)
            nb_ratios.append(None)
            nb_silent.append(None)
            hypotheses.append("mixed_local_context_hypothesis")
            continue

        idx_arr = np.array(nb_rows, dtype=np.int64)
        obs_bins = prefix_act[idx_arr, b_end] - prefix_act[idx_arr, ctx_start]
        hr_weights = (
            hour_counts_prefix[:, b_end] - hour_counts_prefix[:, ctx_start]
        ).astype(np.float64)
        exp_bins = st_hour_base[idx_arr] @ hr_weights

        cur_share = float(np.mean(obs_bins / width))
        exp_share = float(np.mean(exp_bins / width))
        ratio = float(np.sum(obs_bins) / max(float(np.sum(exp_bins)), 0.5))
        n_sil = int(np.sum(obs_bins == 0))

        statuses.append("ok")
        mean_dists.append(mean_km)
        nb_shares.append(cur_share)
        nb_exp_shares.append(exp_share)
        nb_ratios.append(ratio)
        nb_silent.append(n_sil)

        if is_citywide_drop:
            hypotheses.append("collection_or_citywide_drop_hypothesis")
        elif ratio >= 0.80:
            hypotheses.append("local_silence_neighbors_active_hypothesis")
        elif ratio < 0.50:
            hypotheses.append("area_wide_lull_or_night_hypothesis")
        else:
            hypotheses.append("mixed_local_context_hypothesis")

    return episode_signals.with_columns(
        pl.Series("neighbor_context_status", statuses, dtype=pl.String),
        pl.Series("neighbor_mean_dist_km", mean_dists, dtype=pl.Float64),
        pl.Series("neighbor_active_share", nb_shares, dtype=pl.Float64),
        pl.Series("neighbor_expected_hour_share", nb_exp_shares, dtype=pl.Float64),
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
    period_days: float | None = None,
    prior_alerted_episodes: set[str] | frozenset[str] | None = None,
    split_start: datetime | None = None,
) -> dict[str, Any]:
    """Считает согласованную сводку по `continues_120_min` и эпизодам для сплита."""
    online = frame.select(list(ONLINE_SIGNAL_COLUMNS))
    row_sig = score_online_warnings(
        online,
        rule=rule,
        min_early_age_min=min_early_age_min,
        min_prolonged_min=min_prolonged_min,
    )
    ep_sig = deduplicate_episode_signals(
        online,
        row_sig,
        prior_alerted_episodes=prior_alerted_episodes,
        split_start=split_start,
    )
    ep_gt = build_episode_ground_truth(frame, min_prolonged_min=min_prolonged_min)
    if period_days is not None:
        days = period_days
    elif frame.is_empty():
        days = 1.0
    else:
        t_min = cast(datetime, frame["prediction_time"].min())
        t_max = cast(datetime, frame["prediction_time"].max())
        # Полуоткрытый период включает последнее 15-минутное окно
        days = max(((t_max - t_min).total_seconds() + 900.0) / 86400.0, 1.0 / 96.0)
    return {
        "episode_signals": ep_sig,
        "episode_gt": ep_gt,
        "episode_metrics": evaluate_episode_warnings(ep_sig, ep_gt, period_days=days),
        "continues_120_catboost": evaluate_continues_120(
            frame, "predicted_remaining_min", threshold_min=float(min_prolonged_min)
        ),
        "continues_120_b2": evaluate_continues_120(
            frame, "B2", threshold_min=float(min_prolonged_min)
        ),
    }
